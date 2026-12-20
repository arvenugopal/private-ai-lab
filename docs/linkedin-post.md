# LinkedIn post draft

Not posted. Edit freely before you use it.

---

I built a private AI lab on my MacBook. No cloud, no API keys, nothing leaves the machine.

What runs locally:
Qwen3 on Ollama, fully on the Apple GPU
A FastAPI backend and a simple chat page
Local embeddings and a vector store
Answers from my own documents, with citations
A small agent that can search, calculate and check the time

Three things I learned.

First, check the GPU. If the model does not fit in memory, part of it runs on CPU and it
slows down a lot. I added a doctor command that checks this before anything else.

Second, the refusal matters more than the prompt. If nothing in my documents is close to
the question, the app says so and does not call the model at all. That stops most made-up
answers.

Third, containers on a Mac cannot use the GPU. The model runs natively and the app can run
anywhere.

The same design moves to a Linux GPU server by changing configuration, not code. That is
my next step, with an evaluation gate, access control and an audit log.

Code is on my GitHub: github.com/arvenugopal/private-ai-lab

#PrivateAI #LocalLLM #RAG #Ollama #Qwen3 #AIInfrastructure #CloudArchitecture
