# COMP0220 Project Plan: FridgeVision AI & Recipe Chatbot

## **Project Vision**
Create an integrated AI system that uses computer vision to identify fridge contents and a conversational chatbot to suggest recipes, presented through an educational podcast about AI literacy.

## **Architecture Overview**

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer                      │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────────┐  │
│  │   Camera    │  │   Chat UI   │  │   Podcast Demo     │  │
│  │   Input     │  │             │  │   Interface        │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬─────────┘  │
└─────────┼─────────────────┼────────────────────┼────────────┘
          │                 │                    │
┌─────────▼─────────────────▼────────────────────▼────────────┐
│                  Application Logic Layer                     │
│  ┌──────────────────────────────────────────────────────┐  │
│  │           Ingredient → Recipe Mapping Engine         │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────┬─────────────────┬────────────────────┬────────────┘
          │                 │                    │
┌─────────▼─────────────────▼────────────────────▼────────────┐
│                    AI Model Layer                           │
│  ┌─────────────┐                            ┌─────────────┐│
│  │  Vision     │                            │  Dialogue   ││
│  │  Models     │                            │  Models     ││
│  │  (2 CNNs)   │                            │  (3 LLMs)   ││
│  └──────┬──────┘                            └──────┬──────┘│
└─────────┼───────────────────────────────────────────┼───────┘
          │                                           │
┌─────────▼───────────────────────────────────────────▼───────┐
│                    Data Layer                              │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────────┐  │
│  │  Food/      │  │  Recipe     │  │  Conversation      │  │
│  │  Ingredient │  │  Datasets   │  │  Datasets          │  │
│  │  Datasets   │  │             │  │                    │  │
│  └─────────────┘  └─────────────┘  └────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## **Phase 1: Computer Vision System (FridgeVision AI)**

### **1.1 Model Selection & Architecture**

#### **Model 1: Custom CNN (From Scratch Comparison)**
- **Architecture**: 5-7 convolutional layers with batch normalization
- **Purpose**: Demonstrate basic CNN principles for educational value
- **Training Techniques**:
  - L1/L2 regularization for overfitting prevention
  - Data augmentation (rotation, flipping, color jitter)
  - Learning rate scheduling
- **Implementation**: PyTorch with custom architecture

#### **Model 2: Transfer Learning Model**
- **Base Model**: ResNet50 or MobileNetV2 (pre-trained on ImageNet)
- **Fine-tuning Strategy**:
  - Freeze early layers, train classifier head
  - Progressive unfreezing for better adaptation
  - Weighted loss for class imbalance
- **Purpose**: Show benefits of transfer learning for limited data

### **1.2 Dataset Strategy**

#### **Primary Dataset: Food-101**
- 101 food categories, 101,000 images
- **Challenges**: High inter-class similarity, lighting variations
- **Processing**:
  - Filter to 20-30 most relevant fridge ingredients
  - Create balanced subsets for training
  - Apply aggressive augmentation for Model 1 comparison

#### **Secondary Dataset: Custom Fridge Dataset**
- **Collection Method**:
  - Web scraping of food product images
  - Synthetic data generation using GANs (optional extra)
  - Manual collection of real fridge items
- **Size Target**: 5,000-10,000 images across 15-20 categories
- **Annotation**: Bounding boxes for object detection variant

#### **Data Augmentation Pipeline**:
```python
transformations = {
    'basic': [RandomHorizontalFlip(), RandomRotation(10)],
    'advanced': [ColorJitter(), RandomAffine(), GaussianBlur()],
    'fridge_specific': [BrightnessAdjust(), ReflectionSimulation()]
}
```

### **1.3 Training Approach**

#### **Experiment 1: Same Purpose, Different Datasets**
- Train both models on Food-101 subset
- Train both models on augmented Custom Fridge Dataset
- Compare: Accuracy, training time, loss curves

#### **Experiment 2: Different Tasks**
- **Model 1**: Image classification (what food is this?)
- **Model 2**: Object detection + classification (where is the food?)
- Use YOLOv8 or Faster R-CNN for detection
- Integrate outputs for comprehensive fridge analysis

### **1.4 Evaluation Metrics**
- **Primary**: Top-1 accuracy, F1-score per class
- **Secondary**: Inference time, model size
- **Educational**: Visualizations of learned features, confusion matrices

## **Phase 2: Conversational Chatbot (Recipe Assistant)**

### **2.1 Model Selection & Architecture**

#### **Dummy Model (From Scratch)**
- **Architecture**: Small transformer (6 layers, 8 attention heads)
- **Training**: 10 epochs max on small dataset
- **Purpose**: Demonstrate training difficulty, baseline for comparison
- **Dataset**: 1,000 recipe Q&A pairs

#### **Core Model (Fine-tuned)**
- **Base Model**: DistilGPT-2 or GPT-2 Small (124M parameters)
- **Fine-tuning Strategy**:
  - Two-stage fine-tuning:
    1. General conversation ability (DailyDialog)
    2. Recipe-specific knowledge (RecipeQA)
  - LoRA or prefix-tuning for parameter efficiency
- **Dataset Combination**:
  - **Dataset 1**: RecipeQA (10,000+ recipe Q&A pairs)
  - **Dataset 2**: Cooking conversations from Reddit/forums
  - **Mix Ratio**: 70% recipe, 30% general conversation

#### **State-of-the-Art Baseline**
- **Model**: GPT-2 Medium or free API (Cohere, Hugging Face)
- **Purpose**: Performance comparison benchmark
- **Evaluation**: Same benchmarks as core model

### **2.2 Dataset Curation**

#### **RecipeQA Dataset**
- **Source**: Hugging Face datasets
- **Processing**:
  - Filter to common ingredients
  - Add nutritional information context
  - Create difficulty levels (beginner, intermediate, expert)

#### **Conversation Dataset**
- **Sources**:
  - DailyDialog for general conversation flow
  - Cooking subreddits for domain-specific dialogue
  - AI literacy Q&A pairs (custom created)
- **Size**: 50,000+ dialogue turns

#### **Custom AI Literacy Dataset**
- **Creation Method**:
  - Generate Q&A pairs about:
    - How CNNs recognize food
    - How LLMs generate recipes
    - AI ethics in kitchen applications
  - Use GPT-4 to create then manually verify
- **Size**: 500-1,000 educational Q&A pairs

### **2.3 Training Strategy**

#### **Core Model Fine-tuning Steps**:
1. **Warm-up**: Continue pre-training on recipe corpus
2. **Instruction Tuning**: Supervised fine-tuning on Q&A pairs
3. **Reinforcement Learning**: Reward model for helpful, accurate responses
4. **Safety Alignment**: Filter harmful or unsafe recipe suggestions

#### **Comparison Experiments**:
- Core model vs. Core model + AI literacy dataset
- Different dataset mixing ratios
- Impact of conversation dataset size

### **2.4 Evaluation Framework**

#### **Automatic Metrics**:
- **Recipe Accuracy**: BLEU, ROUGE against reference recipes
- **Coherence**: Perplexity, next sentence prediction
- **Safety**: Toxicity scores, harmful content detection

#### **Human Evaluation**:
- **5+ users** interact with all three models
- **Survey Metrics**:
  - Recipe relevance (1-5 scale)
  - Explanation clarity
  - Engagement level
  - Would use again (yes/no)

## **Phase 3: System Integration**

### **3.1 Pipeline Architecture**
```
Camera → Vision Model → Detected Ingredients →
Recipe Mapping Engine → Prompt Construction →
Chatbot → Recipe Suggestion → TTS/Avatar → User
```

### **3.2 Integration Components**
1. **Ingredient-Recipe Mapper**:
   - Knowledge graph of ingredients → recipes
   - Consideration of missing ingredients
   - Dietary restriction filtering

2. **Prompt Engineering**:
   ```python
   prompt_template = """
   Ingredients available: {ingredients}
   User preferences: {preferences}
   Dietary restrictions: {restrictions}

   Suggest 3 recipes using these ingredients.
   Explain why these recipes work well.
   Provide step-by-step instructions.
   """
   ```

3. **Multi-modal Interface**:
   - Real-time camera feed processing
   - Chat interface with typing indicators
   - Optional: Text-to-speech output
   - Optional: Avatar animation

## **Phase 4: Podcast & Educational Content**

### **4.1 Podcast Structure**
1. **Introduction** (5 min):
   - Team intro, project motivation
   - AI literacy importance
   - Demo: "What is deep learning?" question to chatbot

2. **Technical Deep Dive** (10 min):
   - CNN explanation with visual aids
   - LLM fine-tuning process
   - Dataset challenges and solutions

3. **Live Demonstration** (10 min):
   - Scan real fridge items
   - Get recipe suggestions
   - Q&A with chatbot about AI concepts

4. **Sustainability Discussion** (5 min):
   - Energy consumption analysis
   - Environmental impact metric
   - Ethical considerations

### **4.2 Educational Elements**
- **Visualizations**: CNN feature maps, attention patterns
- **Comparisons**: Dummy vs. Core model performance
- **Interactive**: Audience questions to chatbot
- **Metacognition**: Explaining how the system explains itself

## **Phase 5: Evaluation & Sustainability**

### **5.1 Custom Sustainability Metric**
**Recipe Efficiency Score (RES)**:
```
RES = (User Enjoyment Score × Recipe Accuracy) / (Energy Consumption × Training Time)
```
Where:
- **User Enjoyment**: 1-5 scale from surveys
- **Recipe Accuracy**: BLEU score against reference
- **Energy Consumption**: kWh used for inference
- **Training Time**: GPU hours for fine-tuning

### **5.2 Comprehensive Evaluation**
1. **Technical Performance**:
   - Vision: >85% accuracy on test set
   - Chatbot: >0.4 BLEU score, <30 perplexity

2. **User Experience**:
   - >4/5 satisfaction score
   - >70% would use again

3. **Educational Value**:
   - Clear explanations of AI concepts
   - Engaging presentation style
   - Measurable learning outcomes

## **Technical Stack**

### **Core Technologies**:
- **Framework**: PyTorch, Transformers
- **Vision**: torchvision, OpenCV
- **NLP**: Hugging Face Transformers, datasets
- **Frontend**: Streamlit/Gradio for demo
- **Deployment**: Docker, Hugging Face Spaces

### **Computational Requirements**:
- **Training**: GPU with 8GB+ VRAM
- **Inference**: CPU/GPU hybrid for demo
- **Storage**: 50GB+ for datasets

## **Risk Mitigation**

### **Technical Risks**:
1. **Dataset Quality**: Manual verification, data augmentation
2. **Model Convergence**: Early stopping, learning rate scheduling
3. **Integration Issues**: Modular testing, mock components

### **Project Risks**:
1. **Time Constraints**: Prioritize core requirements first
2. **Computational Limits**: Use efficient models, mixed precision
3. **Evaluation Challenges**: Pre-plan user testing sessions

## **Timeline & Milestones**

### **Week 1-2**: Dataset Curation & Model Selection
- Finalize datasets and preprocessing pipelines
- Set up model architectures and training scripts
- Create evaluation framework

### **Week 3-4**: Model Training & Fine-tuning
- Train vision models (both architectures)
- Fine-tune core dialogue model
- Implement dummy and baseline models

### **Week 5**: Integration & Testing
- Build ingredient-recipe mapping engine
- Integrate vision → chatbot pipeline
- System testing and bug fixing

### **Week 6**: User Evaluation & Refinement
- Conduct user testing sessions
- Refine models based on feedback
- Prepare podcast script and visuals

### **Week 7**: Podcast Recording & Final Submission
- Record and edit podcast/video
- Finalize code repository
- Prepare submission package

## **Success Criteria**

### **Minimum Viable Product**:
- 2 functional vision models with >75% accuracy
- 2 dialogue models (dummy + core) with basic conversation
- Integrated pipeline demonstration
- 20-minute educational podcast

### **Stretch Goals**:
- Object detection + classification pipeline
- Text-to-speech and avatar integration
- Comprehensive user evaluation (10+ participants)
- Advanced sustainability analysis
- Real-time camera integration

## **Team Roles & Responsibilities**

### **Vision Team** (2 members):
- Dataset curation and preprocessing
- CNN model implementation and training
- Evaluation and visualization

### **Dialogue Team** (2 members):
- LLM fine-tuning and optimization
- Conversation dataset preparation
- Chatbot interface development

### **Integration & Presentation** (All):
- System pipeline integration
- Podcast script and recording
- User evaluation coordination
- Sustainability analysis

## **Conclusion**

This project plan provides a comprehensive roadmap for building an educational AI system that combines computer vision and natural language processing. By following this structured approach, we can create a compelling demonstration of deep learning applications while meeting all coursework requirements and creating an engaging educational podcast about AI literacy.

The key to success will be maintaining focus on the educational aspect while delivering technically sound implementations. Regular checkpoints and user feedback will ensure we stay on track and create a project that is both technically impressive and educationally valuable.