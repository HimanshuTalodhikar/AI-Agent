from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def add_heading(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    return heading

def main():
    doc = Document()
    
    # Title
    title = doc.add_heading('Assignment: LSTM-Based Sequence Prediction System', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Student Info
    doc.add_paragraph('Name: Lawanya Talodhikar')
    doc.add_paragraph('PRN: 202301040012')
    doc.add_paragraph('')
    
    # Objective
    add_heading(doc, '1. Objective', level=1)
    doc.add_paragraph(
        "To build an LSTM model for sequence prediction (Text Prediction - Next Word) "
        "and deploy it using an industry-relevant approach. The chosen deployment method is an "
        "n8n AI Agent Workflow utilizing the Ollama Llama 3.2 model inside a Docker container."
    )
    
    # Steps Performed
    add_heading(doc, '2. Steps Performed', level=1)
    
    add_heading(doc, 'Step 1: Dataset Collection & Preprocessing', level=2)
    doc.add_paragraph(
        "The 'IMDB Dataset 2.csv' file was loaded. A subset of the first 500 reviews was selected "
        "to allow for faster local training. The text data was preprocessed by converting it to lowercase, "
        "removing HTML tags and punctuation, and finally tokenizing it using Keras Tokenizer. Sequences of "
        "length 5 were generated to predict the next word."
    )
    
    add_heading(doc, 'Step 2: LSTM Model Development', level=2)
    doc.add_paragraph(
        "A Sequential Keras model was developed consisting of:\n"
        "- An Embedding layer\n"
        "- An LSTM layer with 100 units\n"
        "- A Dense output layer with a softmax activation tailored to the total vocabulary size.\n"
        "The trained model was saved as 'lstm_next_word_model.h5' and its weights alongside "
        "the tokenizer data ('tokenizer.pickle') were preserved for inference."
    )
    
    add_heading(doc, 'Step 3: API Deployment (For Agent Integration)', level=2)
    doc.add_paragraph(
        "A FastAPI service was constructed ('lstm_api.py') and bound to port 8081. This service exposes "
        "a '/predict' endpoint that takes in prompt text, pads the sequences, runs the text through the "
        "custom LSTM network, and returns a JSON payload containing the predicted next word and its probability."
    )
    
    add_heading(doc, 'Step 4: Docker & n8n AI Agent Deployment', level=2)
    doc.add_paragraph(
        "A 'docker-compose.yml' configuration was built to launch the n8n automation environment and the "
        "Ollama container locally. The 'llama3.2' model was pulled into Ollama. A specialized n8n workflow "
        "('n8n_workflow.json') was constructed where the Llama 3.2 Advanced AI Agent is equipped with an HTTP "
        "Request tool that calls out to our custom LSTM API on port 8081 to generate text sequence predictions "
        "on demand."
    )
    
    # Mandatory Requirement: Math
    add_heading(doc, '3. Mandatory Requirement: Explain LSTM Mathematical Model', level=1)
    doc.add_paragraph(
        "Long Short-Term Memory (LSTM) networks are a specialized architecture of Recurrent Neural Networks "
        "(RNNs) designed to model chronological sequences and learn long-term dependencies, successfully "
        "addressing the 'vanishing gradient' problem."
    )
    
    add_heading(doc, 'Core Concept: Cell & Hidden States', level=2)
    doc.add_paragraph(
        "At the heart of an LSTM are two streams of information that flow through the sequence of operations:\n"
        "1. Cell State (C_t): The internal memory of the block. It acts as a continuous conveyor belt along "
        "which information from the past can easily flow into the future.\n"
        "2. Hidden State (h_t): The output of the LSTM cell for that specific time step, which is also passed "
        "to the next time step. h_t is equivalent to the system's short-term memory.\n"
        "The magic of LSTM lies in carefully regulating the information on the Cell State through three specialized Gates."
    )
    
    add_heading(doc, 'The Forget Gate (f_t)', level=3)
    doc.add_paragraph(
        "This gate decides what information from the previous cell state should be discarded or kept. "
        "It outputs a number between 0 and 1 for each number in the cell state C_{t-1}.\n"
        "Equation: f_t = \u03C3(W_f \u00b7 [h_{t-1}, x_t] + b_f)"
    )
    
    add_heading(doc, 'The Input Gate (i_t) and Candidate Cell State', level=3)
    doc.add_paragraph(
        "This gate decides what new information will be stored in the cell state. It uses an input gate layer "
        "(sigmoid) and a tanh layer creates a vector of new candidate values, C_bar_t.\n"
        "Equations:\n"
        "i_t = \u03C3(W_i \u00b7 [h_{t-1}, x_t] + b_i)\n"
        "C_bar_t = tanh(W_c \u00b7 [h_{t-1}, x_t] + b_c)\n\n"
        "Update Equation for Cell State:\n"
        "C_t = f_t * C_{t-1} + i_t * C_bar_t"
    )
    
    add_heading(doc, 'The Output Gate (o_t)', level=3)
    doc.add_paragraph(
        "This gate decides what the next hidden state (h_t) should be, based on the newly updated cell state.\n"
        "Equations:\n"
        "o_t = \u03C3(W_o \u00b7 [h_{t-1}, x_t] + b_o)\n"
        "h_t = o_t * tanh(C_t)"
    )
    
    add_heading(doc, 'Significance in Sequence Learning', level=2)
    doc.add_paragraph(
        "By selectively retaining or discarding information across time via these gates, LSTMs effectively "
        "capture both recent input (like local syntax in text prediction) and distant context. This allows "
        "it to generate high-quality sequential predictions, which requires deep contextual understanding."
    )
    
    # Integrity Acknowledgment
    add_heading(doc, '4. Academic Integrity Acknowledgment', level=1)
    doc.add_paragraph(
        "Tools Used: Google DeepMind / Gemini Agent (and referenced Claude AI / ChatGPT techniques)\n"
        "Purpose of Usage: To assist in designing the software architecture, conceptualizing the n8n AI Agent "
        "integration with Llama 3.2, generating boilerplate inference logic for Keras/FastAPI, and articulating "
        "the mathematical model described above.\n"
        "Sections Used: Implementation of FastAPI layer, Docker configuration, n8n_workflow.json bootstrap, "
        "and proof-reading the mathematical explanations."
    )
    
    # Save document
    doc.save('LSTM_Assignment_Lawanya_Talodhikar_202301040012.docx')
    print("Document saved successfully.")

if __name__ == '__main__':
    main()
