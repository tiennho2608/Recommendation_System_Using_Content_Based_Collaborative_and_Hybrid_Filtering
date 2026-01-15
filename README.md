# Vietnam Travel Recommendation System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive AI-powered recommendation system for discovering hotels, restaurants, and tourist attractions across Vietnam's major destinations. Built with multiple state-of-the-art recommendation algorithms and neural network models.

## 🎯 Overview

This system provides personalized travel recommendations using advanced machine learning techniques including collaborative filtering, content-based filtering, hybrid approaches, graph neural networks, and deep learning models. The platform covers 13 major Vietnamese tourist destinations and delivers recommendations through an interactive Streamlit web interface.

## ✨ Key Features

- **Multi-Category Recommendations**: Hotels, restaurants, and tourist attractions
- **13 Major Destinations**: Ha Noi, Ho Chi Minh City, Da Nang, Hoi An, Hue, Nha Trang, Da Lat, Phu Quoc, Con Dao, Ninh Binh, Sapa, Phan Thiet, and Vung Tau
- **Multiple Recommendation Algorithms**:
  - Content-Based Filtering (TF-IDF with Cosine Similarity)
  - Collaborative Filtering (User-based and Item-based)
  - Hybrid Recommendation System
  - Graph Neural Networks (GNN)
  - SVD Matrix Factorization
  - Deep Learning Neural Networks
- **Multiple Similarity Measures**: Cosine, Pearson Correlation, Jaccard Index
- **Interactive Web Interface**: Built with Streamlit for easy user interaction
- **Comprehensive Evaluation**: MSE, R², Precision@10, NDCG@10 metrics

## 🏗️ System Architecture

```
TravelRecommendationSystem/
├── Code/
│   ├── Hotels/                        # Hotel datasets and ground truth (67 CSV files)
│   ├── Restaurants/                   # Restaurant datasets and ground truth (7 CSV files)
│   ├── Attractions/                   # Attraction datasets and ground truth (32 CSV files)
│   ├── project.py                     # Main Streamlit application
│   ├── app.py                         # Alternative entry point
│   ├── recommendation_engine.py       # Core recommendation logic
│   ├── [City].py                      # City-specific hotel recommendation modules
│   ├── [City]At.py                    # City-specific attraction recommendation modules
│   ├── Restaurant.py                  # Restaurant recommendation module
│   ├── MachineLeaning_Predict_Rating_.py   # ML rating prediction models
│   ├── NeuralNetwork_Predict_Rating_.py    # Neural network models
│   └── *.h5                           # Pre-trained neural network weights
└── Dataset.zip                        # Complete dataset archive
```

## 🔧 Technology Stack

- **Python 3.x**
- **Web Framework**: Streamlit
- **Machine Learning**:
  - scikit-learn (TF-IDF, similarity metrics)
  - Surprise (SVD collaborative filtering)
- **Deep Learning**:
  - TensorFlow/Keras (Neural networks)
- **Data Processing**:
  - Pandas
  - NumPy
- **Graph Analysis**: NetworkX
- **Evaluation**: scikit-learn metrics

## 📊 Datasets

The system utilizes **106 datasets** collected from multiple sources:

- **Hotels**: 67 datasets covering 13 Vietnamese cities
- **Restaurants**: 7 datasets with comprehensive dining options
- **Attractions**: 32 datasets for tourist destinations
- **Sources**: Booking.com, TripAdvisor, and other travel platforms

### Dataset Features

**Hotels:**
- User ID, Hotel ID, Hotel Name, Location
- Ratings, Reviews, Distance from centre
- Room Type, Bed Type, Services, Facilities
- Satisfaction, Staff, Cleanliness, Comfort, Value for money, Free WiFi

**Restaurants:**
- User ID, Restaurant Name, Cuisine Type
- Ratings, Reviews, Price Range
- Location, Services, Atmosphere

**Attractions:**
- User ID, Attraction ID, Attraction Name
- Ratings, Reviews, Category
- Location, Features, Visitor Information

## 🚀 Getting Started

### Prerequisites

```bash
pip install streamlit pandas numpy scikit-learn tensorflow keras networkx surprise scipy
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/tiennho2608/TravelRecommendationSystem.git
cd TravelRecommendationSystem
```

2. Extract the dataset:
```bash
unzip Dataset.zip
```

3. Update file paths in the Python modules to match your local directory structure

### Running the Application

```bash
cd Code
streamlit run project.py
```

## 💡 Recommendation Algorithms

### 1. Content-Based Filtering

Uses TF-IDF vectorization on item features (room type, services, details) and calculates cosine similarity to find similar items.

### 2. Collaborative Filtering

**Item-Based:**
- Builds item-user matrices
- Calculates similarity between items using Cosine/Pearson/Jaccard
- Recommends items similar to those the user liked

**User-Based:**
- Creates user-item matrices
- Finds similar users based on rating patterns
- Recommends items liked by similar users

### 3. Hybrid Approach

Combines content-based and collaborative filtering by:
- Aggregating ratings from similar users
- Weighting by content similarity
- Normalizing and ranking final recommendations

### 4. Graph Neural Networks

- Constructs user-item interaction graphs
- Applies PageRank algorithm for influence propagation
- Identifies highly connected and influential recommendations

### 5. SVD Matrix Factorization

Utilizes Surprise library's SVD algorithm for latent factor analysis and rating prediction.

### 6. Neural Network Models

Deep learning models trained on user-item interactions with features like satisfaction, staff quality, facilities, cleanliness, etc.

## 📈 Evaluation Metrics

The system is evaluated using:

- **MSE (Mean Squared Error)**: Prediction accuracy
- **R² Score**: Model fit quality
- **Precision@10**: Relevance of top-10 recommendations
- **NDCG@10**: Ranking quality with position discount

### Best Performance

Based on evaluation, the **User-User Cosine Similarity** model achieved the best overall results across metrics.

## 🎨 User Interface

The Streamlit interface provides:

- **Category Selection**: Hotels, Restaurants, or Attractions
- **Location Selection**: Choose from 13 Vietnamese cities
- **Algorithm Selection**: Pick recommendation method
- **Similarity Measure**: Select distance metric (for collaborative methods)
- **Input**: Enter user name or item name
- **Results**: Top-10 personalized recommendations with details
- **Evaluation**: Performance metrics display

## 📁 Project Structure Details

### City-Specific Modules

Each major city has dedicated modules:
- `HaNoi.py`, `HoChiMinh.py`, `DaNang.py` - Hotel recommendations
- `HaNoi_At.py`, `HoChiMinh_At.py`, `DaNang_At.py` - Attraction recommendations

### Model Files

- `neural_model_hotel.h5` - Pre-trained hotel rating model
- `neural_model_restaurant.h5` - Pre-trained restaurant rating model
- `neural_model_attraction.h5` - Pre-trained attraction rating model

### Ground Truth Files

Each algorithm has ground truth files for evaluation:
- `GroundTruth_contentbased_[City].csv`
- `GroundTruth_item-based_[City].csv`
- `GroundTruth_userbased_[City].csv`
- `GroundTruth_hybrid_[City].csv`

## 🔬 Research Applications

This system demonstrates:

- Comparative analysis of recommendation algorithms
- Performance evaluation across different similarity measures
- Hybrid model effectiveness
- Deep learning integration in recommendation systems
- Graph-based approaches for travel recommendations

## 🚧 Future Enhancements

- **Dataset Expansion**: Incorporate more Vietnamese destinations and international locations
- **Real-time Data Integration**: Connect to live booking and review APIs
- **Advanced Algorithms**: Implement attention mechanisms, transformers, and reinforcement learning
- **Sentiment Analysis**: Integrate NLP for review sentiment extraction
- **Behavioral Prediction**: Add sequential pattern mining for trip planning
- **Mobile Application**: Develop native mobile apps
- **Multi-language Support**: Vietnamese, English, and other languages
- **Social Features**: User profiles, reviews, and trip sharing
- **Context-Aware Recommendations**: Consider time, weather, events, and user context

## 📝 Research Paper

This system is based on research analyzing recommendation systems for travel applications. Key findings:

- Collaborative filtering outperforms content-based approaches
- Hybrid methods show promising results
- User-based cosine similarity achieves best overall performance
- Neural networks effectively predict ratings with high accuracy

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

**Nguyễn Minh Tiến** - Original Author

## 🙏 Acknowledgments

- Data sources: Booking.com, TripAdvisor
- Vietnamese tourism community
- Open-source ML/DL libraries: scikit-learn, TensorFlow, Surprise

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub.

---

**Note**: This is an academic research project. Please update file paths in the code to match your local environment before running.