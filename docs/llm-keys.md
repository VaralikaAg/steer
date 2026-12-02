# Bring your own LLM key

Steer's Doctor (diagnoses) and Scribe (post-mortems) use a language model. By default they use the server's key, if
the server has one. You can give a project its own key instead, from any provider that speaks the OpenAI chat API.

## Add a key

1. Open the project and scroll to **AI provider**. Only project owners see this section.
2. Pick a provider, type a model name and paste your API key. **Show** reveals what you typed.
3. Click **Test and save**. Steer makes one tiny real call with the key first. If the provider refuses it, you see
   the provider's error and nothing is saved.

Saved keys are listed as `…abcd · last used …`. The key itself is never shown again, never sent to the browser, and
never written to logs. If a key starts failing, its last error appears under it.

| Provider | Base URL |
|---|---|
| OpenAI | `https://api.openai.com/v1` |
| Claude (Anthropic) | `https://api.anthropic.com/v1/` |
| Grok (xAI) | `https://api.x.ai/v1` |
| Gemini (Google) | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| Groq | `https://api.groq.com/openai/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Mistral | `https://api.mistral.ai/v1` |
| DeepSeek | `https://api.deepseek.com/v1` |
| Together | `https://api.together.xyz/v1` |
| Ollama (local, no key needed) | `http://localhost:11434/v1` |
| Custom | any OpenAI-compatible URL you type |

The Doctor asks the model to call a tool, so pick a model that supports tool calls.

## Fallback order

The agents try the project's keys in the order you added them. If one fails (a bad key, a rate limit, an outage),
the next one is tried, then the server's own key. If nothing answers, the Scribe writes its template summary and
the Doctor reports the error. To change the order, remove a key and add it again.

**Remove** deletes a key at once. Deleting the project deletes all its keys.

## For server admins

| Variable | What it does |
|---|---|
| `STEER_SECRET_KEY` | Any long random string. Keys are encrypted with it (Fernet). Without it, saving a key fails with a 503; keys are never stored in plain text. If you change it, saved keys can't be decrypted: owners have to add them again. |
| `STEER_BLOCK_PRIVATE_LLM_URLS` | Set to `1` on a shared or hosted server so base URLs can't point at private, loopback, link-local or reserved addresses. Leave it unset when self-hosting so a local Ollama works. |

Key tests are limited to 5 per minute per owner.
