# Quick Content Generation Pipeline

Small manual pipeline for turning a CSV of products and datasheet URLs into product description HTML.

## Input CSV

Required columns:

```csv
sku,label,datasheet_url
```

See `sample/products.csv`.

## Setup

Install dependencies:

```powershell
python -m pip install openai
```

Add your API key to `.env` before running OpenAI-backed stages:

```powershell
OPENAI_API_KEY=sk-your-key-here
```

Or set it for the current PowerShell session:

```powershell
$env:OPENAI_API_KEY="sk-your-key-here"
```

## Run

Import CSV:

```powershell
python run_import.py sample/products.csv
```

Extract structured data from datasheets:

```powershell
python run_extract.py
```

Generate simple product content:

```powershell
python run_generate.py
```

Export final CSV:

```powershell
python run_export.py
```

Final output is written to `output/product_descriptions.csv`.

## Notes

- Extraction and generation use the OpenAI Responses API.
- CSS classes are added deterministically in `pipeline/html_formatter.py`.
- The AI content stage returns structured JSON; it does not generate final CSS classes.
