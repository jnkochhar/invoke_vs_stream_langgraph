## Invoke vs Stream in LangGraph

* **`invoke()`** – Runs the graph fully and returns only the final output.
* **`stream()`** – Runs the graph step-by-step and yields intermediate results in real time.

### Stream Modes

* **`values`** – Streams the full state after each step.
* **`updates`** – Streams only the state changes at each step.
* **`messages`** – Streams LLM message/token outputs.
* **`tasks`** – Streams node/task execution events.