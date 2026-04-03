# ML Lab Course - Quick Reference Guide

> **Concise overview of all lab notebooks with key insights and main algorithms**

## 📂 File Structure Overview
- **23+ Jupyter notebooks** covering complete ML pipeline
- **Topics**: Python basics → Data preprocessing → ML algorithms → Neural networks
- **Libraries**: NumPy, Pandas, Scikit-learn, TensorFlow/Keras

---

## 1. 🐍 Python Fundamentals

### **Colab Basic.ipynb**
- **Purpose**: System environment setup
- **Commands**: `!cat /proc/cpuinfo`, `!cat /proc/meminfo`
- **Learning**: Google Colab basics

### **Numphy.ipynb**
- **Library**: `numpy`
- **Key Functions**: 
  - Array creation: `np.array()`, `np.arange()`, `np.ones()`, `np.zeros()`
  - Properties: `.shape`, `.ndim`, `.size`, `.dtype`
  - Operations: Mathematical functions, reshaping, dot product
- **Purpose**: Foundation for all numerical computations

### **2nd class.ipynb**
- **Libraries**: `pandas`, `matplotlib`, `seaborn`
- **Datasets**: Cricket matches, Student placement data
- **Operations**: 
  - Data loading: `pd.read_csv()`
  - Exploration: `.head()`, `.info()`, `.describe()`
  - Cleaning: `.fillna()`, `.dropna()`, `.isnull()`
  - Visualization: Bar plots, pie charts, histograms

---

## 2. 📊 Data Preprocessing

### **Train_Test_Split.ipynb**
- **Library**: `sklearn.model_selection`
- **Dataset**: Car prices (Mileage, Age → Price)
- **Workflow**: 
  ```
  Data → Features/Target → Train/Test Split → Model → Evaluation
  ```
- **Key Concept**: 80-20 split for unbiased evaluation

---

## 3. 🎯 Supervised Learning

### **Linear Regression**

#### **Lab 3.ipynb**
- **Algorithm**: Linear Regression, SGD Regressor
- **Dataset**: Home prices (Area → Price)
- **Formula**: `y = mx + c`
- **Key Methods**: `.coef_`, `.intercept_`, `.predict()`
- **Use Case**: Continuous value prediction

#### **Task 2.ipynb**
- **Dataset**: Canada income prediction (Year → Income)
- **Additional**: Model saving with `pickle`
- **Application**: Time series forecasting

### **Logistic Regression**

#### **Logistic regression for placement problem.ipynb**
- **Algorithm**: Logistic Regression
- **Dataset**: Student placement (CGPA, IQ → Placement)
- **Type**: Binary classification (0/1)
- **Parameters**: `max_iter=1000`

#### **Logistic Regression for hand note.ipynb**
- **Dataset**: Handwritten digits
- **Type**: Multi-class classification (0-9)
- **Application**: Image classification

### **K-Nearest Neighbors (KNN)**

#### **KNN.ipynb**
- **Algorithm**: `KNeighborsClassifier`
- **Dataset**: Iris flowers (4 features → 3 species)
- **Parameters**: `n_neighbors=11`
- **Evaluation**: Accuracy, confusion matrix, classification report

#### **KNN _Task.ipynb**
- **Dataset**: Handwritten digits (64 features → 10 classes)
- **Focus**: K-value optimization (testing k=1 to 10)
- **Learning**: Finding optimal hyperparameters

### **Support Vector Machine (SVM)**

#### **SVM class.ipynb**
- **Algorithm**: `SVC`
- **Dataset**: Iris classification
- **Variations**:
  - Default SVM
  - RBF kernel for non-linear data
  - Different C values (1, 1000) for regularization
- **Concept**: Maximum margin classification

---

## 4. 🔍 Unsupervised Learning

### **K-Means Clustering**

#### **K_Means.ipynb**
- **Algorithm**: `KMeans`
- **Dataset**: Income data (Age, Income → 3 clusters)
- **Process**:
  1. Basic clustering (without scaling)
  2. Feature scaling with `MinMaxScaler`
  3. Cluster visualization
  4. Elbow method for optimal K
- **Key Learning**: Importance of feature scaling

#### **task_2_KMN.ipynb**
- **Dataset**: Iris (Petal dimensions → 2 clusters)
- **Focus**: Simplified 2D clustering
- **Comparison**: 2-cluster vs 3-cluster analysis

---

## 5. 🧠 Neural Networks & Deep Learning

### **ANN.ipynb**
- **Framework**: `TensorFlow/Keras`
- **Dataset**: Fashion MNIST (28×28 clothing images)
- **Architecture**:
  - Input: Flatten(784)
  - Hidden: Dense(100, ReLU)
  - Output: Dense(10, Softmax)
- **Process**: Data normalization → Training → Evaluation
- **Results**: Training/validation curves

### **Task ANN.ipynb**
- **Dataset**: Graduate admission prediction
- **Type**: Regression (continuous output)
- **Architecture**: 7 inputs → 10 hidden → 10 hidden → 1 output
- **Preprocessing**: Feature scaling with `StandardScaler`

### **CNN.ipynb** - Convolutional Neural Networks
- **Framework**: `TensorFlow/Keras`
- **Dataset**: CIFAR-10 (32×32 color images, 10 classes)
- **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Comparison**:
  - **ANN**: Flatten(32×32×3) → Dense(3000) → Dense(1000) → Dense(10)
  - **CNN**: Conv2D layers for image feature extraction
- **Performance**: CNN typically better for image data
- **Key Concepts**: Filters, kernels, padding, strides

### **flower_classification.ipynb**
- **Algorithm**: Logistic Regression for flower classification
- **Dataset**: Iris (3 species classification)
- **Accuracy**: Multi-class classification performance
- **Application**: Real-world species identification

---

## 6. 📊 Data Visualization

### **matplotlib.ipynb** - Advanced Plotting
- **Library**: `matplotlib.pyplot`
- **Plot Types**:
  - **Line plots**: `plt.plot()` - sine, cosine waves
  - **Scatter plots**: `plt.scatter()` - data point relationships
  - **Bar charts**: `ax.bar()` - categorical comparisons
  - **Pie charts**: `ax.pie()` - proportional data
  - **3D plots**: `Axes3D` - three-dimensional visualization
- **Styling**: Colors, markers, labels, titles
- **Applications**: Mathematical functions, statistical distributions

---

## 7. 📈 Advanced Data Processing

### **4.3. Handling Missing Values.ipynb**
- **Dataset**: Placement dataset with salary missing values
- **Techniques**:
  1. **Imputation Methods**:
     - Median: `fillna(dataset['salary'].median())`
     - Mean: `fillna(dataset['salary'].mean())`
     - Mode: `fillna(dataset['salary'].mode()[0])`
  2. **Dropping Methods**:
     - Drop rows: `dropna(how='any')`
     - Drop columns: `dropna(axis=1)`
- **Analysis**: Distribution checking with `sns.histplot()`
- **Decision Making**: Choose method based on data distribution

### **Stock price prediction.ipynb** - Time Series Analysis
- **Library**: `yfinance` (Yahoo Finance API)
- **Companies**: AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, META, etc.
- **Data Features**: Open, High, Low, Close, Volume
- **Time Period**: 10 years daily data
- **Process**: API → DataFrame → CSV export
- **Application**: Financial data analysis and prediction

### **News scrapping.ipynb** - Web Scraping & NLP
- **Libraries**: `requests`, `BeautifulSoup`, `nltk`
- **Source**: CNN news articles
- **Process**:
  1. Sitemap extraction from CNN
  2. Article URL collection
  3. Content scraping (headlines, text)
  4. Sentiment analysis using VADER
- **APIs**: Mediastack API for news data
- **Applications**: Media monitoring, sentiment analysis

---

## 8. 📈 Model Evaluation & Deployment

### **Task 3.ipynb**
- **Focus**: Data preprocessing and cleaning
- **Dataset**: Hiring data
- **Concepts**: Missing value handling

### **Kaggle API files**
- **Purpose**: External dataset integration
- **Learning**: Working with APIs for data sources

---

## 🔧 Key Libraries Summary

| Library | Purpose | Main Functions |
|---------|---------|----------------|
| **NumPy** | Numerical computing | `array()`, `reshape()`, `mean()` |
| **Pandas** | Data manipulation | `read_csv()`, `fillna()`, `groupby()` |
| **Matplotlib** | Basic plotting | `plot()`, `scatter()`, `hist()`, `bar()`, `pie()` |
| **Seaborn** | Statistical visualization | `heatmap()`, `distplot()`, `histplot()` |
| **Scikit-learn** | Machine learning | Models, preprocessing, metrics |
| **TensorFlow/Keras** | Deep learning | `Sequential()`, `Dense()`, `Conv2D()` |
| **yfinance** | Financial data | `download()` for stock prices |
| **BeautifulSoup** | Web scraping | `find()`, `find_all()` for HTML parsing |
| **NLTK** | Natural language | `SentimentIntensityAnalyzer()` |

---

## 🎯 Algorithm Quick Reference

| Algorithm | Use Case | Key Parameters | Dataset Example |
|-----------|----------|----------------|-----------------|
| **Linear Regression** | Predict numbers | None | House prices, Stock prices |
| **Logistic Regression** | Classify categories | `max_iter` | Student placement, Iris flowers |
| **KNN** | Pattern matching | `n_neighbors` | Iris classification, Digits |
| **SVM** | Complex boundaries | `C`, `kernel` | Iris classification |
| **K-Means** | Find groups | `n_clusters` | Customer segmentation, Income groups |
| **ANN** | Complex patterns | `layers`, `neurons` | Fashion MNIST, Admissions |
| **CNN** | Image recognition | `filters`, `kernel_size` | CIFAR-10, Image classification |

---

## 📋 Standard ML Workflow

```
1. Load Data (pd.read_csv, yfinance.download, web scraping)
2. Explore Data (.head(), .info(), .describe())
3. Handle Missing Values (.fillna(), .dropna(), imputation)
4. Visualize Data (matplotlib plots, seaborn distributions)
5. Split Data (train_test_split)
6. Train Model (.fit())
7. Evaluate Model (.score(), confusion_matrix)
8. Make Predictions (.predict())
9. Deploy/Save Model (pickle, CSV export)
```

---

## 🎓 Exam Essentials

### **Must Remember**:
- **Train-test split**: Always 80-20 or 70-30
- **Feature scaling**: Required for KNN, SVM, Neural Networks
- **Missing values**: Handle before training
- **Evaluation metrics**: Accuracy, confusion matrix
- **Cross-validation**: Better than single train-test split

### **Algorithm Selection**:
- **Regression**: Linear Regression, Neural Networks
- **Classification**: Logistic Regression, KNN, SVM, Neural Networks
- **Clustering**: K-Means
- **Complex patterns**: Neural Networks

### **Common Code Patterns**:
```python
# Data preparation
X = data.drop('target', axis=1)
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model training
model = Algorithm()
model.fit(X_train, y_train)

# Evaluation
accuracy = model.score(X_test, y_test)
predictions = model.predict(X_test)
```

---

## 🏆 Key Takeaways

1. **Data Quality > Algorithm Choice**: Clean data beats fancy algorithms
2. **Always Validate**: Use train-test split or cross-validation
3. **Start Simple**: Begin with basic algorithms before complex ones
4. **Visualize Everything**: Plots help understand data and results
5. **Scale Features**: Especially important for distance-based algorithms
6. **Handle Missing Data**: Critical preprocessing step
7. **Compare Models**: Test multiple algorithms to find the best

**Total Lab Coverage**: Complete ML pipeline from data loading to model deployment with hands-on experience in all major algorithm categories.

---

*This guide covers your entire ML lab course in a concise format. Focus on understanding the workflow and when to use each algorithm for your quiz success!* 🚀
