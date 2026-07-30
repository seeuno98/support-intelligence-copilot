# API Key Rotation

An expired API key causes authentication requests to return HTTP 401. Create a new key in the account console, replace the old value in the `SUPPORT_API_KEY` environment variable, and restart the client application. Revoke the expired key after confirming the new key works. Never paste API keys into tickets or logs.
