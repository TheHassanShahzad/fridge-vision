# COMP0220 - Deep Learning for Robotics and AI Coursework Deliverables

## Project: FridgeVision AI & Recipe Chatbot Podcast

### **Project Overview**
We are building an AI-powered system that combines computer vision for fridge inventory management with a conversational chatbot trained on recipes. The system will participate in an educational podcast about "AI Literacy for Everyone," demonstrating practical applications of deep learning in everyday life.

### **Core Components**

#### **1. Computer Vision System (FridgeVision AI)**
- **Objective**: Recognize food items inside a refrigerator using computer vision
- **Models Required**: Two different CNN architectures using transfer learning
- **Datasets**: Curated food/ingredient datasets with challenging variations
- **Integration**: Vision system connected to chatbot for recipe suggestions

#### **2. Conversational Chatbot (Recipe Assistant)**
- **Objective**: Provide recipe suggestions based on detected ingredients
- **Models Required**: Three dialogue models as per requirements:
  - **Dummy Model**: Trained from scratch with minimal epochs
  - **Core Model**: Fine-tuned pre-trained model on recipe datasets
  - **State-of-the-Art Model**: Baseline comparison model (free version)
- **Datasets**: Minimum 2 datasets for core model fine-tuning

### **Mandatory Deliverables**

#### **A. Technical Implementation**
1. **Two Image Recognition Models**:
   - Model 1: CNN with explained training techniques (L1/L2 regularization, data augmentation)
   - Model 2: ResNet or similar architecture with transfer learning
   - Both models trained on different food/ingredient datasets
   - Comparison of performance metrics and training behaviors

2. **Three Dialogue Models**:
   - Dummy model (trained from scratch, few epochs)
   - Core model (fine-tuned on recipe datasets)
   - State-of-the-art baseline model
   - Benchmark evaluation across all models

3. **System Integration**:
   - Vision system outputs → Chatbot inputs
   - Real-time ingredient detection → Recipe suggestion pipeline

#### **B. Evaluation Components**
1. **Benchmark Evaluation**:
   - Accuracy, F1-score, training time comparisons
   - Loss function analysis across different datasets
   - Hallucination tracking for chatbot

2. **User Evaluation**:
   - 5+ users interacting with the system
   - Satisfaction surveys and engagement metrics
   - Comparison between core and state-of-the-art models

3. **Sustainability Impact Assessment**:
   - Custom metric for environmental impact evaluation
   - Energy consumption analysis
   - User enjoyment vs. computational cost analysis

#### **C. Podcast/Video Presentation (20-30 minutes)**
1. **Introduction** (5 minutes):
   - Team introduction and project objectives
   - Target audience: General public interested in AI applications
   - Humorous AI literacy question demonstration

2. **Technical Presentation** (10 minutes):
   - Architecture overview of both vision and dialogue systems
   - Dataset curation and training process
   - Benchmark results and comparisons

3. **Live Demonstration** (10 minutes):
   - FridgeVision AI detecting real food items
   - Chatbot providing recipe suggestions
   - Interactive Q&A with the chatbot about AI concepts

4. **Sustainability Discussion** (5 minutes):
   - Environmental impact methodology
   - Results and conclusions
   - Ethical considerations of AI deployment

### **Optional/Extra Credit Components**

1. **Advanced Features**:
   - Text-to-speech for chatbot voice
   - Avatar face for chatbot presentation
   - Real-time camera integration for fridge scanning

2. **Enhanced Models**:
   - Additional fine-tuning variations for dialogue models
   - Object detection + classification pipeline
   - Image generation for synthetic training data

3. **User Experience**:
   - Extended user testing (10+ participants)
   - Sentiment analysis of interactions
   - Long-term engagement tracking

### **Technical Requirements**

#### **Datasets Needed:**
1. **Vision Datasets**:
   - Food-101 or similar food classification dataset
   - Custom fridge ingredient dataset (collected or curated)
   - Data augmentation transformations for comparison

2. **Dialogue Datasets**:
   - RecipeQA or similar recipe question-answering dataset
   - Cooking conversation datasets
   - General Q&A datasets for AI literacy

#### **Models to Implement:**
1. **Vision**:
   - CNN (custom architecture)
   - ResNet50/MobileNetV2 (transfer learning)
   - Optional: YOLO for object detection

2. **Dialogue**:
   - Dummy: Small transformer trained from scratch
   - Core: Fine-tuned DistilGPT-2 or similar
   - Baseline: GPT-2 or free API model for comparison

#### **Evaluation Metrics:**
- **Vision**: Top-1 accuracy, F1-score, inference time
- **Dialogue**: BLEU, ROUGE, perplexity, user satisfaction scores
- **System**: End-to-end accuracy, response time, user engagement

### **Timeline & Checkpoints**

1. **Week 5 Checkpoint**:
   - Audience definition and justification
   - Model selection and architectural decisions
   - Dataset sourcing strategy

2. **Week 7 Checkpoint**:
   - Finalized datasets
   - Training approach documentation
   - Evaluation metrics defined

3. **Final Submission**:
   - Complete code repository
   - 20-30 minute podcast/video
   - All evaluation results

### **Success Criteria**

1. **Minimum Requirements (50 marks)**:
   - 2 functional vision models with different datasets
   - 2 functional dialogue models (dummy + core)
   - Clear explanation of architecture and decisions
   - Basic sustainability discussion

2. **Full Marks Potential (100 marks)**:
   - Creative implementation and challenging datasets
   - Multiple fine-tuning variations tested
   - Text-to-speech and user evaluation implemented
   - Comprehensive sustainability analysis
   - Engaging podcast presentation

### **Constraints & Limitations**

1. **Resource Constraints**:
   - Must stay within module-provided computational resources
   - No paid models for core implementations
   - Open-source tools and libraries only

2. **Ethical Considerations**:
   - Privacy protection for any user data collected
   - Transparent AI explanations for educational purposes
   - Environmental impact awareness

### **Expected Learning Outcomes**

Through this project, we will demonstrate:
- Micro and macro applications of deep learning methods
- Practical experience with CNNs for computer vision
- Dataset curation, handling, and training expertise
- Large language model development and evaluation
- Methodological and user-centric model evaluation
- AI literacy communication skills for general audiences