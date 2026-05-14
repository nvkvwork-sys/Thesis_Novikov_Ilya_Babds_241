"""Start the API server. Reads PORT from environment variable."""
import os
import uvicorn

port = int(os.environ.get("PORT", 8000))
uvicorn.run("api.main:app", host="0.0.0.0", port=port)
