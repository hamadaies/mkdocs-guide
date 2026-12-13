# Notebook exercises

[The runner](exercises.py) replays the [original notebook](https://github.com/halimo22/agents-lab/blob/28d9c31f309cabef301d1c6e67b2550b339620d9/agents_rag_lab.ipynb) in two fresh Python processes. The recorded runs used Ollama on a Colab T4. The script skips the package installation cell, graph display and printing the reasoning buffer. It runs the examples in order, then performs exercises 2 through 5 with the 14B model. The added handbook page lives in a temporary checkout.

## 1. What changed with Qwen 3 14B?

Compare [4B Instruct](results/4b-instruct.txt) with [14B](results/14b.txt) by cell number.

- In cell 14, the direct answer to the sibling puzzle changed from 3 to 2. Both missed the correct answer, 1. Sally is one of the two sisters. The separate reasoning model stayed at 4B in both runs, as specified in the notebook.
- In cell 30, neither model remembered Alex in the 256-token window. Both recovered the name with 8,192 tokens.
- In cell 79, 4B said it lacked reliable information about Nebula. The larger model supplied unsupported policy details. After retrieval both gave the documented one-week rotation and EUR 300 weekly stipend.
- In cell 89, both recalled Tokyo and declined to guess the dog's name. The prompt about Biscuit was outside the agent's memory.

## 2. How many hours until midnight?

At 09:25:08 in New York on December 13, 2026, the direct answer was 2.5811 hours. It used noon as the endpoint. The reference interval to the next midnight was 14 hours, 34 minutes and 52 seconds, or 52,492 / 3,600 = 14.5811 hours rounded to four decimals. The agent called calculator with hour 9, minute 25 and second 8 and returned 14.5811. The tool subtracts timestamps so changes in the UTC offset count toward elapsed time.

## 3. Adding a handbook page

The runner writes the following fictional policy to `handbook/docs/people/expenses.md`, rebuilds the section 14 index and creates a new handbook agent.

```md
# Expenses

Submit receipts in Pebble within 17 days of purchase.
```

When asked where and when to submit receipts, the agent retrieved the new page and returned Pebble and 17 days.

## 4. Summarizing after four messages

The condition changed from more than six to more than four. The retained message counts after each turn were 2, 4, 2, 4, 2, 4, 2. The newest turn stays verbatim. The first summary kept Alex's job and Python preference. The second added Cairo and Biscuit. The third kept cycling but lost the earlier mention of studying AI agents. The last Linux message was still in the recent turns. Summary memory is lossy.

## 5. An unanswered question

The agent searched for a yearly electric bicycle allowance. It retrieved expenses, the learning budget and paid leave. It correctly said the handbook did not mention the allowance. The annual EUR 1,000 learning budget would have been a plausible but unsupported answer.

## Reproduction

From this repository, with Ollama running and the dependencies installed, run the commands below. The 14B model needs substantially more memory than the app. Output files go into the current directory. The exercise numbers in the 14B log mark the additional runs.

```sh
ollama pull qwen3:4b-instruct
ollama pull qwen3:4b
ollama pull qwen3:14b
ollama pull nomic-embed-text
uv run python exercises.py
```
