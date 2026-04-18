# LSTM-Based Sequence Prediction System Assignment

## Academic Integrity Acknowledgment
- **Tools Used**: Google DeepMind / Gemini Agent (and referenced Claude AI / ChatGPT techniques)
- **Purpose of Usage**: To assist in designing the software architecture, conceptualizing the n8n AI Agent integration with Llama 3.2, generating boilerplate inference logic for Keras/FastAPI, and articulating the mathematical model described below.
- **Sections Used**: Implementation of FastAPI layer, Docker configuration, `n8n_workflow.json` bootstrap, and proof-reading the mathematical explanations.

---

## The LSTM Mathematical Model

Long Short-Term Memory (LSTM) networks are a specialized architecture of Recurrent Neural Networks (RNNs) designed to model chronological sequences and learn long-term dependencies, successfully addressing the "vanishing gradient" problem commonly found in traditional RNNs.

### Core Concept: Cell & Hidden States
At the heart of an LSTM are two streams of information that flow through the sequence of operations:
1. **Cell State ($C_t$)**: The internal memory of the block. It acts as a continuous conveyor belt along which information from the past can easily flow into the future with only minor linear interactions.
2. **Hidden State ($h_t$)**: The output of the LSTM cell for that specific time step, which is also passed to the next time step. $h_t$ is equivalent to the system's "short-term memory."

The magic of LSTM lies in carefully regulating the information on the Cell State through three specialized **Gates**.

### 1. The Forget Gate ($f_t$)
This gate decides what information from the previous cell state should be discarded or kept.
It looks at the previous hidden state ($h_{t-1}$) and the current input ($x_t$), and outputs a number between 0 and 1 for each number in the cell state $C_{t-1}$. A "1" means "keep this completely," while a "0" means "get rid of this completely."

**Equation:**
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$
*(where $\sigma$ is the sigmoid function, $W_f$ are the weights, and $b_f$ is the bias)*

### 2. The Input Gate ($i_t$) and Candidate Cell State ($\tilde{C}_t$)
This gate decides what new information will be stored in the cell state. It has two parts:
- The **input gate layer** uses a sigmoid activation to decide which values will be updated.
- A **tanh layer** creates a vector of new candidate values, $\tilde{C}_t$, that could be added to the state.

**Equations:**
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)$$

With $f_t$, $i_t$, and $\tilde{C}_t$ calculated, the LSTM updates the old cell state ($C_{t-1}$) into the new cell state ($C_t$):

**Update Equation:**
$$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$$

### 3. The Output Gate ($o_t$)
This gate decides what the next hidden state ($h_t$) should be. The hidden state is based on the newly updated cell state, but is filtered by the output gate.

**Equations:**
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t * \tanh(C_t)$$

### Significance in Sequence Learning
By selectively retaining or discarding information across time via these gates, LSTMs effectively capture both recent input (like local syntax in text prediction) and distant context (like the main topic of a movie review). This allows it to generate high-quality sequential predictions, such as the next word in a sentence, which requires deep contextual understanding.

In this assignment, this theory is put into practice by deploying a Next-Word text predictor on the IMDB dataset while embracing modern AI orchestration through an `n8n` agentic workflow powered by Llama 3.2.
