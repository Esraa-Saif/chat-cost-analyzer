# Chat Cost Analyzer

A Python script that calls the OpenAI Chat Completions API and reports
token usage and cost for every request, logging everything to a CSV file.

## Setup

pip install -r requirements.txt
Create a .env file in the project root:

OPENAI_API_KEY=your-key-here
## Usage

python analyzer.py "Your question here"
python analyzer.py --summary
## Notes

- Update the PRICING dictionary in analyzer.py to match current prices.
- Never commit your .env file.