# Policy Q&A Assistant: Evaluation Write-up

## Evaluation snapshot

The current [results.csv](./results.csv) snapshot records 11 correctly answered
questions, 3 correctly refused questions, and 1 failed request out of 15. The
failure is question 11, which asks for both a hotel limit and the approval
required for a related expense. The evaluation script recorded a request timeout after
100 seconds, rather than an incorrect answer. This cross-policy question is a
useful stress case because it requires evidence from more than one policy and the resp.

These results only describe one run, and it is not meant for production yet. Just a simple AI assistant with basic RAG implemented. Cloudflare Workers AI and Pinecone are external services, so latency, model, output, availability, and rate limits can change between runs and affect results. So, the results might vary for different runs.

## Where the assistant failed

I solved several model-response errors during development:

- **Output token/response limit:** Cloudflare returned `finish_reason='length'`
  when generation reached its output limit which was initially 512 tokens. The current assistant has a max token limit of 4,096 completion tokens and asks for short answers, but a larger output
  limit cannot override the model's own context or service limits. I used free plans so the rates are limited
- **Empty or invalid model response:** Responses included no text content even
  with a `stop` finish reason, as well as invalid JSON. The earlier JSON-schema
  response mode was not compatible with the configured model. The assistant
  now requests JSON in the prompt, parses it locally, and reports empty,
  malformed, and truncated responses explicitly.
- **Invalid citation:** Asking the model to reproduce exact policy quotes led
  to citations that did not match retrieved text because the model sometimes returned slightly different quotes. The current implementation gives evidence IDs to the model and maps accepted IDs back to exact source quotes. Unknown or malformed references still fail rather than producing unsupported citations.
- **Authentication and timeouts:** A Cloudflare 401 authentication error
  occurred during embedding, and provider calls also timed out. Check that the
  configured token is a Workers AI API token for the matching account and that you are connected to the internet.

## What should improve

Question 11 should remain in the test set. There needs to be improvement in latency by measuring
retrieval for both required policy sections and reducing unnecessary context
sent to the model without dropping either required citation. It takes an average of 30 seconds for the assistant to respond to questions

The [evaluate_results.py](./evaluate_results.py) evaluator uses hand-written
fact phrases and citation checks. It is useful for regression checks, but can
miss valid paraphrases or accept an answer that mentions a required phrase
without fully explaining it.I stiil need to expand the rubric and manually review borderline results.

## Known limitations

The assistant can answer only from the policy files it has indexed. Retrieval
uses a fixed top-k and score threshold, so relevant evidence may be missed,
especially for questions spanning multiple policies. The evaluator covers only
15 predefined questions and cannot establish general accuracy. Automated tests
mock provider and vector-database calls; they verify parsing, validation, and
API behavior but do not replace a live evaluation with valid credentials.

Finally, `/ask` now returns exception messages so failures are diagnosable and
the evaluator can preserve the cause. Detailed provider errors may expose
the logic behind the implementatio of the assistant; before exposing the service publicly,
anyone implementing the logic in this repo should consider returning a sanitized client message while keeping full details in server logs.
