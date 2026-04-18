#!/bin/bash

echo "Checking if Ollama container is running..."
if [ "$(docker inspect -f '{{.State.Running}}' ollama_llama3_2)" = "true" ]; then
    echo "Ollama container is running. Pulling llama3.2 model..."
    docker exec -it ollama_llama3_2 ollama pull llama3.2
    echo "Model llama3.2 successfully pulled!"
else
    echo "Error: Ollama container (ollama_llama3_2) is not running. Please start it using docker-compose up -d before running this script."
fi
