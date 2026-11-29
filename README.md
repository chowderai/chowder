<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://chowder.ai/assets/chowder-readme-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://chowder.ai/assets/chowder-readme-banner.png">
    <img src="https://chowder.ai/assets/chowder-readme-banner.png" alt="Chowder cat mascot and wordmark" width="100%">
  </picture>
  <br>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0" height="20"></a>
    <!-- After publishing 0.1.0, use https://img.shields.io/pypi/v/chowder.svg and link to https://pypi.org/project/chowder/. -->
    <a href="https://docs.chowder.ai/installation"><img src="https://img.shields.io/badge/pypi-v0.1.0%20soon-3776ab.svg" alt="PyPI: v0.1.0 coming soon" height="20"></a>
  <br>
    <a href="https://chowder.ai">Website</a> ·
    <a href="https://docs.chowder.ai">Docs</a> ·
    <a href="https://chowder.ai/blog">Blog</a> ·
    <a href="https://x.com/chowderai">X</a> ·
    <a href="https://www.linkedin.com/company/chowderai">LinkedIn</a> ·
    <a href="https://discord.chowder.ai">Discord</a>
</div>

## Chowder

Chowder is an AI-native SQL engine for multimodal data analytics.

Run SQL on documents, text, images, video, audio, and more. AI inference is part of the query plan.

## Quickstart

Install Chowder with [uv](https://docs.astral.sh/uv/getting-started/installation/) on macOS or Linux.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install chowder
```

Start querying multimodal data with SQL. This example uses `read_documents()` to parse PDF pages and `infer()` to return a `BOOLEAN` answer for each page.

```python
import chowder

SQL = """
SELECT
    source,
    page_number,
    content, -- Parsed PDF page in Markdown
    blocks, -- Layout regions with text and bounding boxes
    infer(
        content,
        'Does this page explain the business reasons behind declining revenue?',
        BOOLEAN -- Return a typed Boolean answer
    ) AS inference
FROM read_documents('hf://buckets/chowderai/chowder-demo/pdf/data/*.pdf')
WHERE source LIKE '%att-management-discussion-and-analysis-2020.pdf'
AND tokens(content) < 2048 -- Filter by model token count
LIMIT 5;
"""

relation = chowder.sql(SQL)  # Executable query plan

# Stream Arrow batches
for batch in relation:
    print(batch)

# Or materialize as a DataFrame
result = relation.to_polars()
```

Define the AI output schema using native SQL types such as `BOOLEAN`, `STRUCT`, and `ARRAY`.
Typed `infer` outputs include confidence scores; `STRUCT` and `ARRAY` outputs mirror
scores through their nested values. TEXT confidence measures token likelihood, not
the probability that the response is correct.

```sql
SELECT
    convo_id,
    infer(
        convo_transcript,
        'Analyze this customer support conversation.',
        STRUCT<
            resolution ENUM('resolved', 'unresolved', 'escalated'), -- Constrain the allowed labels
            sentiment ENUM('positive', 'neutral', 'negative'),
            summary VARCHAR,
            action_items ARRAY<VARCHAR>
        >
    ).output AS analysis
FROM read_parquet('hf://datasets/chowderai/cust-convo/data/*.parquet')
WHERE convo_id = 21569;
```

Create embeddings from text and images in a shared vector space with `embed()`.

```sql
SELECT
    title,
    embed(content).output AS embedding
FROM read_parquet('hf://buckets/chowderai/chowder-demo/parquet/data/amazon-reviews/*.parquet')
LIMIT 3;
```

```sql
SELECT
    source,
    embed(image).output AS embedding
FROM read_images('hf://buckets/chowderai/chowder-demo/image/data/amazon-products/drinking-cup/*.jpg')
LIMIT 3;
```

Try Chowder’s [multimodal table functions](#multimodal-table-functions) on real datasets.

```sql
SELECT * FROM read_documents('hf://buckets/chowderai/chowder-demo/pdf/data/*.pdf') LIMIT 5;
SELECT * FROM read_images('hf://buckets/chowderai/chowder-demo/image/data/misc/*.jpg') LIMIT 5;
SELECT * FROM read_videos('hf://buckets/chowderai/chowder-demo/video/data/*.mp4') LIMIT 5;
SELECT * FROM read_audio('hf://buckets/chowderai/chowder-demo/audio/data/*.mp3') LIMIT 5;
SELECT * FROM read_mcap('hf://buckets/chowderai/chowder-demo/mcap/data/road-spray-car-following.mcap') LIMIT 5;
SELECT * FROM read_parquet('hf://datasets/chowderai/cust-convo/data/*.parquet') LIMIT 5;
```

Explore Chowder’s [AI column functions](#ai-column-functions) for inference, embeddings, nearest neighbors, and clustering.

## Command line

Install the Chowder CLI:

```bash
uv tool install chowder
```

Run SQL from a query, file, or piped input:

```bash
chowder sql "SELECT 42 AS answer"
chowder sql --file query.sql --format jsonl
echo 'SELECT 42 AS answer' | chowder sql
```

Run `chowder --help` for available commands and options.

## Local MCP server

[Install the Chowder CLI](#command-line) and add Chowder to your MCP client’s configuration:

```json
{
  "mcpServers": {
    "chowder": {
      "command": "chowder",
      "args": ["mcp"]
    }
  }
}
```

The Chowder MCP `query` tool lets your AI agent run SQL using your local filesystem access and credentials.

## Query data where it lives

Read data directly from local disk or remote storage using your existing credentials and permissions.

Supported remote data sources include:

- Hugging Face datasets and buckets
- Amazon S3
- Google Cloud Storage
- Azure Blob Storage
- Direct HTTPS URLs

See the [data sources documentation](https://docs.chowder.ai/reference/sources/overview) for more details.

## Why Chowder?

Chowder brings AI directly into SQL so you can analyze multimodal datasets with the query language you already know and love.

- AI is part of the query plan — Inference returns native SQL types you can filter, join, and aggregate. Chowder optimizes the query plan to avoid unnecessary AI compute.
- Local first, built to scale — Run on your machine with inference accelerated by Apple Silicon or NVIDIA GPUs. Offload AI compute to Chowder Cloud for fast and cost-efficient inference at scale.
- Your data, your control — Query data where it lives with your existing credentials and permissions. No data migration required.
- Built for analytical inference — Run task-specific models optimized for high-throughput batch inference across large datasets.

## Chowder architecture

Introducing AI-native OLAP for multimodal data. [Explore the architecture](https://docs.chowder.ai/concepts/architecture).

Chowder’s core engine is written in Rust and built on [Apache Arrow](https://arrow.apache.org/) and [Apache DataFusion](https://datafusion.apache.org/).

[![Chowder architecture: multimodal data flows through a columnar SQL engine into typed Arrow results, with local or remote AI compute](assets/chowder-architecture.png)](assets/chowder-architecture.png)

## Chowder SQL functions

### Multimodal table functions

| Function | Description |
| --- | --- |
| [`read_documents()`](https://docs.chowder.ai/reference/table-functions/read-documents) | Parse PDF pages into Markdown and layout blocks |
| [`read_images()`](https://docs.chowder.ai/reference/table-functions/read-images) | Read images and their metadata |
| [`read_videos()`](https://docs.chowder.ai/reference/table-functions/read-videos) | Extract video frames and timestamped speech |
| [`read_audio()`](https://docs.chowder.ai/reference/table-functions/read-audio) | Read audio windows and transcriptions |
| [`read_mcap()`](https://docs.chowder.ai/reference/table-functions/read-mcap) | Read robotics messages and camera frames |
| [`read_parquet()`](https://docs.chowder.ai/reference/table-functions/read-parquet) | Read columnar tables |

Native `read_csv`, `read_json`, and `read_parquet` refresh local and object-store
file selections and metadata between executions, including saved relations,
views, and prepared statements. Keep source files stable during each query.
Saved relations keep their bound columns, types, and file or directory selector.
Recreate a relation to infer a new schema, to read a source that had no matching
files when it was bound, or if a path switches between a file and a directory.

CSV files in a source must use the same column order. Parquet keeps DataFusion's
normal footer cache, so a rewrite preserving size and modification time may reuse
the previous footer. Hugging Face file selections still resolve when the
relation is created.

### AI column functions

| Function | Description |
| --- | --- |
| [`infer()`](https://docs.chowder.ai/reference/functions/infer) | Classify, answer questions, and extract typed results |
| [`tokens()`](https://docs.chowder.ai/reference/functions/tokens) | Count tokens and bound model inputs |
| [`embed()`](https://docs.chowder.ai/reference/functions/embed) | Embed text and images in a shared vector space |
| [`sim()`](https://docs.chowder.ai/reference/functions/sim) | Rank results by cosine similarity |
| [`neighbors()`](https://docs.chowder.ai/reference/functions/neighbors) | Find each record's nearest neighbors |
| [`clusterize()`](https://docs.chowder.ai/reference/functions/clusterize) | Group similar records into clusters |

See the [models documentation](https://docs.chowder.ai/concepts/models) for the models used in Chowder.

## Chowder Cloud

Offload AI compute to managed GPUs for fast and cost-efficient analytical inference at
scale. SQL execution and result caching stay in your application.

To enable remote compute for `chowder.Engine()` and `chowder.sql()`, use the
endpoint and token from your Cloud dashboard.

```bash
export CHOWDER_REMOTE=1
export CHOWDER_API_URL="<your Cloud endpoint>"
export CHOWDER_API_TOKEN="<your Cloud token>"
```

| Variable | Purpose |
| --- | --- |
| `CHOWDER_REMOTE` | Set to `1` to opt into remote compute. Local execution is the default. |
| `CHOWDER_API_URL` | Flight endpoint. A nonblank endpoint is required for remote compute unless you pass `location=` to `chowder.Engine()`. |
| `CHOWDER_API_TOKEN` | Account credential used for remote compute. |

To offload individual jobs, save the endpoint and token without setting
`CHOWDER_REMOTE`, and use `chowder.Engine(remote=True)` for those jobs.
`chowder.Engine(remote=False)` forces local execution even with `CHOWDER_REMOTE=1`.
Passing `location=` opts that engine into remote compute and takes precedence over
`CHOWDER_API_URL`.

[Get started with Chowder Cloud](https://docs.chowder.ai/cloud/quickstart).

## Contributing

See the [contribution guidelines](CONTRIBUTING.md) for source development instructions and the contributor license agreement requirement.

## License and attribution

Chowder is licensed under the
[Apache License 2.0](LICENSE). Redistributed copies must preserve the applicable
license and attribution notices; see [NOTICE](NOTICE) and
[third-party notices](THIRD_PARTY_NOTICES.txt).
Third-party components retain their own copyrights and license terms.

Copyright 2026 Queryboost Inc. DBA Chowder AI
