# Company Policy Q&A Assistant

Python Flask service that retrieves numbered sections from `policies/` using
[Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) embeddings
and the [Pinecone vector database](https://docs.pinecone.io/), then uses a
Cloudflare Workers AI chat model `(glm-4.7-flash)` that can be changed to any other model  to answer
with verifiable policy citations. Questions that cannot be answered from
retrieved policy text are refused.

Requires Python 3.10 or newer.

## Run locally

1. Create and activate a virtual environment:
   #### Windows (PowerShell)
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   #### Linux / macOS
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies and create your local environment file:
   #### Windows (PowerShell)
   ```powershell
   python -m pip install -r requirements.txt
   Copy-Item .env.example .env
   ```
   #### Linux / macOS
   ```bash
   python -m pip install -r requirements.txt
   cp .env.example .env
   ```

3. Create a free Cloudflare account, open **Workers AI** in the dashboard, and
   choose **Use REST API** to create a Workers AI API token and copy your
   Account ID. Add both values and your Pinecone API key to `.env`, then start
   the service:

   ```bash
   python app.py
   ```

   The token needs Workers AI Read and Edit permissions. Keep it private and do
   not commit `.env`. See [Cloudflare's REST API setup](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
   and the [Pinecone documentation](https://docs.pinecone.io/) for more details.

The service listens on port `8000` by default. Change `PORT` in `.env` to use
another port. Before serving requests, startup embeds the policy sections,
creates the Pinecone serverless index if needed, and upserts the sections. The
configured index must use the same embedding dimension as the selected
embedding model. The default Cloudflare embedding model creates 768-dimensional
vectors; the Cloudflare model settings can be changed in `.env`. A new
Pinecone index name is used by default to avoid reusing an index created with
Mistral embeddings.

Workers AI's free allocation is 10,000 Neurons per day across models. Requests
stop when the free daily allocation is exceeded. Pinecone requires its own
account and API key; its Starter plan has separate usage limits. Cloudflare and
Pinecone calls use a 60-second timeout by default. Configure
`PROVIDER_TIMEOUT_MS` in `.env` to change this value; it is measured in
milliseconds.

### Troubleshooting authentication errors

Replace every example value in `.env`; values such as `your_cloudflare_api_token`
and `your_pinecone_api_key` are placeholders and are not usable credentials.
For Cloudflare 401 errors, use a Workers AI API token (not a Global API Key),
ensure it has Workers AI Read and Edit permissions, and make sure the Account ID
belongs to the same account. Store only the token itself, without a `Bearer `
prefix, then restart the app.

## API

- `GET /health` returns `{"status":"ok"}`.
- `POST /ask` accepts JSON such as:

  ```json
  {"question":"How much paternity leave do I get?"}
  ```

An answered response includes one or more exact quotes and their policy file
IDs and top-level section numbers. A refusal has `answered: false` and an empty
citations array. Invalid questions return a JSON error with status `422`;
provider or configuration failures return the logged exception message as a
JSON error with status `500`.

## Run the tests

With the project's virtual environment activated, run the offline test suite
from the project directory:

```powershell
python -m unittest discover -s tests -v
```

These tests cover the API, assistant response handling, and evaluation logic.
Provider and Pinecone calls are mocked, so this suite does not require valid
Cloudflare or Pinecone credentials and does not make live service requests.

## Evaluation

Start the service, then run this separate script from the project directory:

```powershell
python evaluate_results.py
```

It posts all 15 questions from `test_questions.csv` to `http://127.0.0.1:8000/ask`
and writes the responses, citation IDs, outcome, and failure notes to
`results.csv`. The script checks required answer facts and citation sections
against the policy files. Outcomes are `CORRECTLY ANSWERED`,
`CORRECTLY REFUSED`, or `FAILED`; partially correct answers count as
`CORRECTLY ANSWERED`.
Request failures and invalid API responses are recorded as `FAILED` with an
explanation in `notes`, and the script continues with the remaining questions.
The `answer` column retains the Cloudflare Workers AI response for failed
answers when the API returned one.

The script prints counts for all three outcomes after writing the CSV. Live
evaluation requires a running service and valid Cloudflare Workers AI
and Pinecone credentials in `.env`.