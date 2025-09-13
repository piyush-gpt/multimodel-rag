# Multimodal RAG (PDF with Images)

A sophisticated Retrieval-Augmented Generation (RAG) system that processes PDF documents containing both text and images, enabling unified search and question-answering across multimodal content using CLIP embeddings and GPT-4 Vision.

## 🚀 Features

- **Unified Multimodal Processing**: Seamlessly handles both text and images from PDF documents
- **CLIP-based Embeddings**: Uses OpenAI's CLIP model for unified text and image embeddings
- **Intelligent Retrieval**: FAISS vector store for efficient similarity search across multimodal content
- **GPT-4 Vision Integration**: Leverages GPT-4's vision capabilities for comprehensive understanding
- **Base64 Image Encoding**: Optimized image storage and transmission for LLM processing
- **Chunked Text Processing**: Intelligent text splitting with overlap for better context retention

## 🏗️ Architecture

```
PDF Document → Text Extraction + Image Extraction
                    ↓
            CLIP Embeddings (Unified)
                    ↓
            FAISS Vector Store
                    ↓
            Query Processing
                    ↓
            GPT-4 Vision Response
```

## 📋 Prerequisites

- Python 3.8+
- OpenAI API Key
- CUDA-compatible GPU (recommended for CLIP model)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd mutimodel-rag
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Create a .env file
   echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
   ```

## 📦 Dependencies

```
torch>=1.9.0
transformers>=4.20.0
langchain>=0.1.0
langchain-community>=0.0.20
langchain-core>=0.1.0
PyMuPDF>=1.20.0
Pillow>=9.0.0
numpy>=1.21.0
scikit-learn>=1.0.0
faiss-cpu>=1.7.0  # or faiss-gpu for GPU support
python-dotenv>=0.19.0
```

## 🚀 Quick Start

1. **Place your PDF file** in the project directory (e.g., `multimodal_sample.pdf`)

2. **Run the notebook**
   ```bash
   jupyter notebook main.ipynb
   ```

3. **Execute all cells** to process your PDF and set up the RAG system

4. **Test with example queries**:
   ```python
   # Example queries
   queries = [
       "What does the chart show about revenue trends?",
       "Summarize the main findings from the document",
       "What visual elements are present in the document?"
   ]
   ```

## 🔧 Core Components

### 1. PDF Processing
- **Text Extraction**: Extracts and chunks text content from PDF pages
- **Image Extraction**: Converts PDF images to PIL format and stores as base64
- **Metadata Tracking**: Maintains page numbers and content types

### 2. CLIP Embeddings
- **Unified Embeddings**: Same embedding space for text and images
- **Normalized Vectors**: Unit-normalized embeddings for better similarity search
- **Batch Processing**: Efficient processing of multiple content types

### 3. Vector Store
- **FAISS Integration**: High-performance similarity search
- **Precomputed Embeddings**: Optimized storage and retrieval
- **Metadata Preservation**: Maintains document context and type information

### 4. Retrieval System
- **Semantic Search**: CLIP-based similarity search across modalities
- **Context Assembly**: Intelligent combination of text and image context
- **Ranking**: Top-k retrieval with relevance scoring

### 5. Response Generation
- **GPT-4 Vision**: Multimodal understanding and response generation
- **Context Integration**: Seamless combination of text and visual information
- **Structured Output**: Clear, informative responses with source attribution

## 📊 Example Usage

```python
# Initialize the system (after running all notebook cells)
query = "What does the chart show about revenue trends?"
answer = multimodal_pdf_rag_pipeline(query)
print(answer)
```

**Sample Output:**
```
Retrieved 2 documents:
  - Text from page 0: Annual Revenue Overview...
  - Image from page 0

Answer: The chart shows that revenue increased steadily over the three quarters. 
Q1 had the lowest revenue (blue bar), Q2 saw higher revenue (green bar), and Q3 
had the highest revenue (red bar). The most significant jump occurred between Q2 
and Q3, indicating strong growth in the third quarter.
```

## 🎯 Key Features Explained

### Unified Embedding Space
- CLIP model creates embeddings in the same vector space for both text and images
- Enables direct similarity comparison between textual queries and visual content
- Supports cross-modal retrieval (text query → image results, image query → text results)

### Intelligent Chunking
- Text is split into 500-character chunks with 100-character overlap
- Preserves context while enabling granular retrieval
- Each chunk is independently embedded and searchable

### Base64 Image Storage
- Images are converted to base64 format for GPT-4 Vision compatibility
- Efficient storage and transmission
- Maintains image quality while enabling LLM processing

### Metadata Tracking
- Each document includes page number, content type, and unique identifiers
- Enables source attribution and context preservation
- Supports filtering and organization of retrieved content

## 🔍 Advanced Configuration

### Customizing Chunk Size
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Increase for longer context
    chunk_overlap=200  # Increase for better continuity
)
```

### Adjusting Retrieval Parameters
```python
def retrieve_multimodal(query, k=10):  # Increase k for more context
    # ... existing code ...
```

### Model Configuration
```python
# Use different CLIP model
clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
```

