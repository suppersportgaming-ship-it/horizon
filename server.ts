import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: "50mb" }));

  // Server-side default API keys come from environment variables only
  // (GROQ_API_KEY_1 / GROQ_API_KEY_2 / GROQ_API_KEY_3), never hardcoded here.
  const DEFAULT_GROQ_KEYS: string[] = [];

  // Track the active key index globally on the server to preserve state across requests
  let activeKeyIndex = 0;

  // Chat proxy route supporting both Groq LLMs and Gemini fallback
  app.post("/api/chat", async (req, res) => {
    try {
      const { mode, messages, hasImage, customApiKeys } = req.body;

      // Build rotation key pool
      const rawKeys: string[] = [];

      // 1. Add custom keys provided by the client if they exist
      if (customApiKeys && Array.isArray(customApiKeys)) {
        customApiKeys.forEach((key: any) => {
          if (typeof key === "string" && key.trim()) {
            rawKeys.push(key.trim());
          }
        });
      }

      // 2. Add keys configured in environment variables
      if (process.env.GROQ_API_KEY_1) rawKeys.push(process.env.GROQ_API_KEY_1.trim());
      if (process.env.GROQ_API_KEY_2) rawKeys.push(process.env.GROQ_API_KEY_2.trim());
      if (process.env.GROQ_API_KEY_3) rawKeys.push(process.env.GROQ_API_KEY_3.trim());

      // 3. Fall back to old single environment variable if present
      if (process.env.GROQ_API_KEY) {
        rawKeys.push(process.env.GROQ_API_KEY.trim());
      }

      // 4. Always append the fresh and active default key pool to ensure we always have capacity
      DEFAULT_GROQ_KEYS.forEach((key) => {
        if (key && key.trim()) {
          rawKeys.push(key.trim());
        }
      });

      // Deduplicate keeping original order, and filter out any empty values
      const keysPool = Array.from(new Set(rawKeys)).filter(Boolean);

      // Ensure index is within range of currently available keys
      if (activeKeyIndex >= keysPool.length) {
        activeKeyIndex = 0;
      }

      // Default Groq models
      let model = "llama-3.3-70b-versatile";
      if (hasImage) {
        model = "llama-3.2-11b-vision-preview";
      } else if (mode === "chat") {
        model = "llama-3.1-8b-instant"; // Ultra-fast Normal AI mode
      } else if (mode === "roast") {
        model = "llama-3.1-8b-instant"; // Ultra-fast Roast Master mode for stress relief
      } else if (mode === "ignition" || mode === "normal") {
        model = "llama-3.1-8b-instant"; // Ultra-fast Ignition Mode (formerly normal mode)
      } else if (mode === "pro") {
        model = "deepseek-r1-distill-llama-70b"; // DeepSeek reasoning / thinking Ignition 2.0 mode
      } else if (mode === "code") {
        model = "llama-3.3-70b-versatile"; // Medium-speed excellent quality Ignition Pro coding model
      }

      const formattedMessages = messages.map((m: any) => {
        let content = m.content;
        if (Array.isArray(content)) {
          // Re-format image blocks for Groq compatible structure
          content = content.map((c: any) => {
            if (c.type === "image_url") {
              return {
                type: "image_url",
                image_url: {
                  url: c.image_url?.url || ""
                }
              };
            }
            return c;
          });
        }
        return {
          role: m.role === "model" || m.role === "assistant" ? "assistant" : m.role,
          content: content
        };
      });

      // Attempt calls cycling through keys
      let success = false;
      let replyText = "";
      let attempts = 0;
      let usedKeyIndex = activeKeyIndex;

      while (attempts < keysPool.length && !success) {
        const targetIndex = (activeKeyIndex + attempts) % keysPool.length;
        const currentKey = keysPool[targetIndex];
        usedKeyIndex = targetIndex;

        try {
          console.log(`Attempting Groq API call with Key Slot ${targetIndex + 1} (${currentKey.substring(0, 10)}...)`);
          const groqResponse = await fetch("https://api.groq.com/openai/v1/chat/completions", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "Authorization": `Bearer ${currentKey}`
            },
            body: JSON.stringify({
              model: model,
              messages: formattedMessages,
              temperature: 0.7
            })
          });

          const actualGroqResponse = groqResponse;

          if (actualGroqResponse.ok) {
            const data = await actualGroqResponse.json();
            replyText = data.choices?.[0]?.message?.content || "";
            success = true;
            // Update active key globally so subsequent calls start from this working key
            activeKeyIndex = targetIndex;
            console.log(`✓ Successful response with Key Slot ${targetIndex + 1}`);
            break;
          } else {
            const errorText = await actualGroqResponse.text();
            console.warn(`⚠️ Groq Key Slot ${targetIndex + 1} exhausted/failed with status ${actualGroqResponse.status}. Error:`, errorText);
            attempts++;
          }
        } catch (err: any) {
          console.error(`❌ Connection error on Key Slot ${targetIndex + 1}:`, err.message);
          attempts++;
        }
      }

      if (success) {
        return res.json({ reply: replyText, activeKeySlot: usedKeyIndex + 1 });
      }

      // Robust fallback to Google Gemini if Gemini API key is configured
      if (process.env.GEMINI_API_KEY) {
        console.log("Groq API unavailable or failed. Falling back to Gemini...");
        const ai = new GoogleGenAI({
          apiKey: process.env.GEMINI_API_KEY,
          httpOptions: {
            headers: {
              "User-Agent": "aistudio-build"
            }
          }
        });

        const systemMessage = messages.find((m: any) => m.role === "system");
        const systemInstruction = systemMessage ? (typeof systemMessage.content === "string" ? systemMessage.content : JSON.stringify(systemMessage.content)) : undefined;

        const otherMessages = messages.filter((m: any) => m.role !== "system");

        const contents = otherMessages.map((m: any) => {
          const role = m.role === "assistant" || m.role === "model" ? "model" : "user";
          if (Array.isArray(m.content)) {
            const parts = m.content.map((part: any) => {
              if (part.type === "text") {
                return { text: part.text };
              } else if (part.type === "image_url" && part.image_url?.url) {
                const url = part.image_url.url;
                const matches = url.match(/^data:([^;]+);base64,(.+)$/);
                if (matches) {
                  return {
                    inlineData: {
                      mimeType: matches[1],
                      data: matches[2]
                    }
                  };
                }
              }
              return { text: typeof part === "string" ? part : JSON.stringify(part) };
            });
            return { role, parts };
          } else {
            return { role, parts: [{ text: m.content || "" }] };
          }
        });

        let geminiResponse;
        let geminiSuccess = false;
        let geminiErrorMsg = "";

        // Try modern standard Gemini models in sequence with high availability
        const geminiModelsToTry = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.5-pro", "gemini-3.5-flash", "gemini-3.1-flash-lite"];
        
        for (const modelName of geminiModelsToTry) {
          if (geminiSuccess) break;
          
          let retries = 0;
          const maxRetries = 2;
          while (retries <= maxRetries && !geminiSuccess) {
            try {
              console.log(`Attempting Gemini API call with model: ${modelName} (Attempt ${retries + 1}/${maxRetries + 1})...`);
              geminiResponse = await ai.models.generateContent({
                model: modelName,
                contents: contents,
                config: {
                  systemInstruction: systemInstruction
                }
              });
              
              if (geminiResponse && geminiResponse.text) {
                geminiSuccess = true;
                replyText = geminiResponse.text;
                break;
              }
            } catch (geminiErr: any) {
              geminiErrorMsg = geminiErr?.message || String(geminiErr);
              console.warn(`⚠️ Gemini API call with model ${modelName} failed on attempt ${retries + 1}:`, geminiErrorMsg);
              retries++;
              if (retries <= maxRetries) {
                // Wait briefly before retrying, increasing with backoff
                await new Promise((resolve) => setTimeout(resolve, 800 * retries));
              }
            }
          }
        }

        if (geminiSuccess) {
          return res.json({ reply: replyText });
        } else {
          const fallbackFriendlyMessage = `⚠️ **Creator Studio API Rate Limit**

The primary AI models (Llama/Groq) and the backup AI models (Gemini-3.5-Flash / Gemini-3.1-Flash-Lite) are currently experiencing high demand or key rate limits.

**Error Details:** 
* Primary Engine (Groq): Configured keys failed or exhausted.
* Backup Engine (Gemini): ${geminiErrorMsg || "Service temporarily unavailable (503 / High Demand)"}.

**How to resolve this:**
1. Please wait a few seconds and try resubmitting your prompt.
2. Under the **API Rotation Pool** in the sidebar, you can insert your own personal keys in **Slot 1, 2, or 3** to obtain dedicated, private API quota.`;
          return res.json({ reply: fallbackFriendlyMessage });
        }
      }

      const defaultFallbackMessage = `⚠️ **Creator Studio Configuration Notice**

The primary AI models (Llama/Groq) failed, and no backup Google Gemini API Key is configured on the server.

Please check the project environment settings or enter your own private keys under the **API Rotation Pool** panel in the sidebar to run prompts directly.`;
      return res.json({ reply: defaultFallbackMessage });
    } catch (error: any) {
      console.error("Proxy endpoint crashed:", error);
      res.status(500).json({ error: error.message });
    }
  });

  // Vercel deployment proxy route to bypass CORS
  app.post("/api/deploy", async (req, res) => {
    try {
      const { codeContent, vercelToken, apiKeyToInject, customSubdomain } = req.body;
      if (!vercelToken) {
        return res.status(400).json({ error: "Vercel Access Token is required." });
      }

      let finalCode = codeContent;
      if (apiKeyToInject) {
        finalCode = finalCode.replace(/YOUR_API_KEY_HERE/g, apiKeyToInject);
      }

      const projName = "horizon-ai-app-" + Math.random().toString(36).substring(2, 8);

      const payload = {
        name: projName,
        files: [
          {
            file: "index.html",
            data: finalCode
          }
        ],
        projectSettings: {
          framework: null
        }
      };

      const response = await fetch("https://api.vercel.com/v13/deployments", {
        method: "POST",
        headers: {
          "Authorization": `Bearer ${vercelToken}`,
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      const data = await response.json() as any;
      if (!response.ok) {
        return res.status(response.status).json({ error: data?.error?.message || "Vercel deployment failed." });
      }

      // If customSubdomain is provided, associate it with the newly created Vercel project
      let subdomainStatus = null;
      if (customSubdomain && typeof customSubdomain === "string" && customSubdomain.trim()) {
        const cleanDomain = customSubdomain.trim().toLowerCase();
        try {
          const domainResponse = await fetch(`https://api.vercel.com/v9/projects/${projName}/domains`, {
            method: "POST",
            headers: {
              "Authorization": `Bearer ${vercelToken}`,
              "Content-Type": "application/json"
            },
            body: JSON.stringify({ name: cleanDomain })
          });
          
          const domainData = await domainResponse.json() as any;
          if (domainResponse.ok) {
            subdomainStatus = {
              success: true,
              domain: cleanDomain,
              data: domainData
            };
          } else {
            console.error("Vercel domain mapping failed:", domainData);
            subdomainStatus = {
              success: false,
              error: domainData?.error?.message || "Could not map custom subdomain."
            };
          }
        } catch (domainErr: any) {
          console.error("Vercel domain mapping error:", domainErr);
          subdomainStatus = {
            success: false,
            error: domainErr.message
          };
        }
      }

      return res.json({
        ...data,
        subdomainStatus
      });
    } catch (error: any) {
      console.error("Vercel proxy deploy error:", error);
      res.status(500).json({ error: error.message });
    }
  });

  // Google OAuth Authorization URL endpoint
  app.get("/api/auth/google/url", (req, res) => {
    try {
      const clientId = process.env.GOOGLE_CLIENT_ID;
      const clientSecret = process.env.GOOGLE_CLIENT_SECRET;

      if (!clientId || !clientSecret) {
        return res.status(400).json({ error: "GOOGLE_NOT_CONFIGURED" });
      }

      const appUrl = process.env.APP_URL ? process.env.APP_URL.replace(/\/$/, "") : "";
      const redirectUri = appUrl ? `${appUrl}/auth/callback` : `${req.protocol}://${req.get("host")}/auth/callback`;

      const params = new URLSearchParams({
        client_id: clientId.trim(),
        redirect_uri: redirectUri,
        response_type: "code",
        scope: "openid profile email",
        access_type: "offline",
        prompt: "consent"
      });

      const authUrl = `https://accounts.google.com/o/oauth2/v2/auth?${params.toString()}`;
      return res.json({ url: authUrl });
    } catch (error: any) {
      console.error("Error creating Google OAuth URL:", error);
      res.status(500).json({ error: error.message });
    }
  });

  // Google OAuth Callback endpoint to exchange code for user profile
  app.get(["/auth/callback", "/auth/callback/"], async (req, res) => {
    const { code } = req.query;
    if (!code) {
      return res.status(400).send("No authorization code provided by Google.");
    }

    const clientId = process.env.GOOGLE_CLIENT_ID;
    const clientSecret = process.env.GOOGLE_CLIENT_SECRET;
    const appUrl = process.env.APP_URL ? process.env.APP_URL.replace(/\/$/, "") : "";
    const redirectUri = appUrl ? `${appUrl}/auth/callback` : `${req.protocol}://${req.get("host")}/auth/callback`;

    try {
      // Exchange code for tokens
      const tokenResponse = await fetch("https://oauth2.googleapis.com/token", {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded"
        },
        body: new URLSearchParams({
          code: code as string,
          client_id: clientId ? clientId.trim() : "",
          client_secret: clientSecret ? clientSecret.trim() : "",
          redirect_uri: redirectUri,
          grant_type: "authorization_code"
        })
      });

      if (!tokenResponse.ok) {
        const errText = await tokenResponse.text();
        console.error("Google token exchange error:", errText);
        return res.status(500).send(`Google Token Exchange failed: ${errText}`);
      }

      const tokenData = await tokenResponse.json() as any;
      const accessToken = tokenData.access_token;

      if (!accessToken) {
        return res.status(500).send("No access token returned from Google.");
      }

      // Fetch user profile info
      const userInfoResponse = await fetch("https://www.googleapis.com/oauth2/v3/userinfo", {
        headers: {
          "Authorization": `Bearer ${accessToken}`
        }
      });

      if (!userInfoResponse.ok) {
        const errText = await userInfoResponse.text();
        console.error("Google userinfo fetch error:", errText);
        return res.status(500).send(`Failed to fetch user profile from Google: ${errText}`);
      }

      const userInfo = await userInfoResponse.json() as any;
      const userProfile = {
        id: userInfo.sub,
        name: userInfo.name || "Google User",
        givenName: userInfo.given_name || userInfo.name?.split(" ")[0] || "User",
        email: userInfo.email,
        picture: userInfo.picture || "https://lh3.googleusercontent.com/a/default-user=s96-c"
      };

      // Return postMessage script to communicate with App.tsx and auto-close popup
      return res.send(`
        <!DOCTYPE html>
        <html>
          <head>
            <title>Authentication Successful</title>
            <style>
              body {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                background-color: #12151c;
                color: #eae6da;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                height: 100vh;
                margin: 0;
                text-align: center;
              }
              .spinner {
                border: 3px solid rgba(255, 255, 255, 0.1);
                width: 36px;
                height: 36px;
                border-radius: 50%;
                border-left-color: #e3a13d;
                animation: spin 1s linear infinite;
                margin-bottom: 20px;
              }
              @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
              h2 { color: #fff; margin-bottom: 10px; font-weight: 600; }
              p { color: #9aa0ad; font-size: 14px; margin-top: 0; }
            </style>
          </head>
          <body>
            <div class="spinner"></div>
            <h2>Sign-In Successful!</h2>
            <p>Syncing profile with Studio Workspace...</p>
            <script>
              try {
                if (window.opener) {
                  window.opener.postMessage({
                    type: 'OAUTH_AUTH_SUCCESS',
                    user: ${JSON.stringify(userProfile)}
                  }, '*');
                  setTimeout(() => {
                    window.close();
                  }, 600);
                } else {
                  window.location.href = '/';
                }
              } catch (err) {
                console.error("postMessage error:", err);
                document.body.innerHTML = "<h2>Authentication Completed</h2><p>Please close this tab and return to the application.</p>";
              }
            </script>
          </body>
        </html>
      `);
    } catch (error: any) {
      console.error("Google Auth Callback error:", error);
      res.status(500).send(`Google authentication failed: ${error.message}`);
    }
  });


  // Serve assets with Vite in development, static files in production
  async function configureVite() {
    if (process.env.NODE_ENV !== "production" && !process.env.VERCEL) {
      const vite = await createViteServer({
        server: { middlewareMode: true },
        appType: "spa",
      });
      app.use(vite.middlewares);
    } else {
      const distPath = path.join(process.cwd(), "dist");
      app.use(express.static(distPath));
      app.get("*", (req, res) => {
        res.sendFile(path.join(distPath, "index.html"));
      });
    }
  }

  configureVite().then(() => {
    if (!process.env.VERCEL) {
      app.listen(PORT, "0.0.0.0", () => {
        console.log(`Server running on port ${PORT}`);
      });
    }
  }).catch((err) => {
    console.error("Failed to initialize server:", err);
  });

export default app;
