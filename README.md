🧩 Project Overview

This Chrome plugin:

Saves any webpage you visit (skipping private ones like Gmail, WhatsApp, etc.)

Uses Ollama’s nomic-embed-text model to create semantic embeddings locally

Stores the vectors in a FAISS index for fast similarity search

Lets you search across your saved pages using natural language queries

Opens the matching webpage and highlights the relevant text!

⚙️ Tech Stack

🧠 Ollama (nomic-embed-text) → Local embedding model

🧩 FAISS → Vector similarity search

🐍 Flask (Python) → Backend server & API

🌐 Chrome Extension (Manifest v3) → Frontend & UI

💾 Pickle + JSON → Persistent metadata store

🧠 Concepts Covered

Building your own semantic search engine

Using local AI models for privacy and speed

Connecting Chrome Extensions to backend APIs

Managing FAISS indices and embeddings

Highlighting matched text dynamically