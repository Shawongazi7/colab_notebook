# ML Lab Quiz Questions & Answers


---

## 🐍 Python Fundamentals & Libraries

### **NumPy Questions**

**Q1.** Which NumPy function creates an array with values from 0 to 9?
a) `np.zeros(10)`  b) `np.ones(10)`  c) `np.arange(10)`  d) `np.random(10)`
**Answer:** c) `np.arange(10)`

**Q2.** What does `array.shape` return for a 3×4 matrix?
a) `12`  b) `(3, 4)`  c) `[3, 4]`  d) `3, 4`
**Answer:** b) `(3, 4)`

**Q3.** Which function reshapes an array to 2×3 dimensions?
**Answer:** `reshape()`

**Q4.** The `.ndim` attribute returns the _______ of an array.
**Answer:** dimensions

**Q5.** Which NumPy function calculates the mean of an array?
a) `np.average()`  b) `np.mean()`  c) `np.median()`  d) `np.sum()`
**Answer:** b) `np.mean()`

### **Pandas Questions**

**Q6.** Which function loads a CSV file in pandas?
**Answer:** `read_csv()`

**Q7.** The `head()` function shows the first _______ rows by default.
**Answer:** 5

**Q8.** Which method checks for missing values in a DataFrame?
a) `isnull()`  b) `isna()`  c) `missing()`  d) Both a and b
**Answer:** d) Both a and b

**Q9.** To fill missing values with median, we use:
**Answer:** `fillna()`

**Q10.** The function to get basic statistics of numerical columns is:
**Answer:** `describe()`

---

## 📊 Data Preprocessing

### **Train-Test Split Questions**

**Q11.** What is the typical train-test split ratio in machine learning?
a) 50-50  b) 70-30  c) 80-20  d) 90-10
**Answer:** c) 80-20

**Q12.** In `train_test_split(X, y, test_size=0.2)`, what percentage is used for training?
**Answer:** 80%

**Q13.** The purpose of train-test split is to:
a) Increase data size  b) Reduce overfitting  c) Evaluate model performance  d) Clean data
**Answer:** c) Evaluate model performance

**Q14.** Which library provides the `train_test_split` function?
**Answer:** sklearn

**Q15.** In the car price dataset, the features (X) are _______ and _______.
**Answer:** Mileage, Age

---

## 🎯 Supervised Learning - Regression

### **Linear Regression Questions**

**Q16.** The linear regression equation is:
a) `y = mx + c`  b) `y = mx²+ c`  c) `y = m/x + c`  d) `y = mx - c`
**Answer:** a) `y = mx + c`

**Q17.** In linear regression, `.coef_` represents the:
**Answer:** slope

**Q18.** The `.intercept_` in linear regression is the _______ value.
**Answer:** y-intercept

**Q19.** Which algorithm is good for large datasets as an alternative to Linear Regression?
a) KNN  b) SVM  c) SGD Regressor  d) Logistic Regression
**Answer:** c) SGD Regressor

**Q20.** Linear regression is used for predicting _______ values.
**Answer:** continuous

### **Logistic Regression Questions**

**Q21.** Logistic regression is used for:
a) Regression  b) Classification  c) Clustering  d) Dimensionality reduction
**Answer:** b) Classification

**Q22.** In the placement dataset, the target variable has values:
**Answer:** 0 and 1

**Q23.** Which parameter helps logistic regression converge?
a) `n_neighbors`  b) `max_iter`  c) `n_clusters`  d) `kernel`
**Answer:** b) `max_iter`

**Q24.** The features used in placement prediction are _______ and _______.
**Answer:** CGPA, IQ

**Q25.** Logistic regression outputs _______ instead of exact values.
**Answer:** probabilities

---

## 🎯 Supervised Learning - Classification

### **K-Nearest Neighbors (KNN) Questions**

**Q26.** In KNN, the 'K' represents:
a) Number of features  b) Number of classes  c) Number of neighbors  d) Number of clusters
**Answer:** c) Number of neighbors

**Q27.** The Iris dataset has _______ features and _______ classes.
**Answer:** 4, 3

**Q28.** In KNN with k=5, the prediction is based on:
a) Closest neighbor  b) Majority vote of 5 neighbors  c) Average of 5 neighbors  d) Random selection
**Answer:** b) Majority vote of 5 neighbors

**Q29.** Which distance metric does KNN use by default?
**Answer:** Euclidean

**Q30.** For KNN, it's recommended to use _______ values of K to avoid ties.
**Answer:** odd

**Q31.** The handwritten digits dataset has _______ features per image.
**Answer:** 64

**Q32.** KNN is called a _______ learner because it doesn't learn during training.
**Answer:** lazy

### **Support Vector Machine (SVM) Questions**

**Q33.** SVM tries to find the _______ margin between classes.
**Answer:** maximum

**Q34.** Which kernel is used for non-linear classification in SVM?
a) `linear`  b) `rbf`  c) `poly`  d) Both b and c
**Answer:** d) Both b and c

**Q35.** The C parameter in SVM controls:
a) Number of features  b) Regularization  c) Number of classes  d) Kernel type
**Answer:** b) Regularization

**Q36.** High C value in SVM means:
a) Soft margin  b) Hard margin  c) More regularization  d) Fewer support vectors
**Answer:** b) Hard margin

**Q37.** The data points closest to the decision boundary are called:
**Answer:** support vectors

---

## 🔍 Unsupervised Learning

### **K-Means Clustering Questions**

**Q38.** K-Means is used for:
a) Classification  b) Regression  c) Clustering  d) Feature selection
**Answer:** c) Clustering

**Q39.** In the income dataset, K-Means groups people by _______ and _______.
**Answer:** Age, Income

**Q40.** The Elbow method helps determine:
a) Optimal K value  b) Best features  c) Training time  d) Accuracy
**Answer:** a) Optimal K value

**Q41.** WCSS stands for:
**Answer:** Within-Cluster Sum of Squares

**Q42.** Feature scaling is _______ for K-Means clustering.
a) Optional  b) Required  c) Not needed  d) Harmful
**Answer:** b) Required

**Q43.** Which preprocessing technique is used before K-Means?
**Answer:** MinMaxScaler

**Q44.** K-Means algorithm iteratively updates:
**Answer:** centroids

**Q45.** The _______ shows cluster centers in K-Means.
**Answer:** cluster_centers_

---

## 🧠 Neural Networks & Deep Learning

### **Artificial Neural Network Questions**

**Q46.** Fashion MNIST contains images of size:
a) 32×32  b) 28×28  c) 64×64  d) 256×256
**Answer:** b) 28×28

**Q47.** The Flatten layer converts 28×28 images to _______ dimensional input.
**Answer:** 784

**Q48.** Which activation function is commonly used in hidden layers?
a) sigmoid  b) softmax  c) relu  d) linear
**Answer:** c) relu

**Q49.** The output layer for 10-class classification uses _______ activation.
**Answer:** softmax

**Q50.** Neural network pixel values are normalized by dividing by:
**Answer:** 255

**Q51.** The Fashion MNIST dataset has _______ classes.
**Answer:** 10

**Q52.** Which optimizer is commonly used for neural networks?
a) SGD  b) Adam  c) RMSprop  d) Adagrad
**Answer:** b) Adam

**Q53.** For multi-class classification, the loss function used is:
**Answer:** sparse_categorical_crossentropy

**Q54.** In the admission prediction ANN, the output layer has _______ neuron(s).
**Answer:** 1

**Q55.** StandardScaler is used for:
**Answer:** feature scaling

### **Convolutional Neural Network (CNN) Questions**

**Q56.** CIFAR-10 dataset contains images of size:
a) 28×28  b) 32×32  c) 64×64  d) 224×224
**Answer:** b) 32×32

**Q57.** CIFAR-10 has _______ classes.
**Answer:** 10

**Q58.** Which of these is NOT a CIFAR-10 class?
a) airplane  b) automobile  c) flower  d) cat
**Answer:** c) flower

**Q59.** CNN stands for:
**Answer:** Convolutional Neural Network

**Q60.** In CNN, Conv2D layer is used for:
a) Flattening  b) Feature extraction  c) Classification  d) Normalization
**Answer:** b) Feature extraction

**Q61.** The Conv2D layer parameter that determines feature map size is:
a) filters  b) kernel_size  c) padding  d) strides
**Answer:** a) filters

**Q62.** CNN is better than ANN for _______ data.
**Answer:** image

---

## 📊 Data Visualization

### **Matplotlib Questions**

**Q63.** Which function creates a line plot in matplotlib?
a) `plt.scatter()`  b) `plt.plot()`  c) `plt.bar()`  d) `plt.pie()`
**Answer:** b) `plt.plot()`

**Q64.** To create a scatter plot, we use:
**Answer:** `plt.scatter()`

**Q65.** For 3D plotting, we need to import:
a) `mpl_toolkits.mplot3d`  b) `matplotlib.pyplot`  c) `seaborn`  d) `numpy`
**Answer:** a) `mpl_toolkits.mplot3d`

**Q66.** Which matplotlib function creates a pie chart?
**Answer:** `plt.pie()`

**Q67.** To add a title to a plot, use:
a) `plt.label()`  b) `plt.title()`  c) `plt.name()`  d) `plt.header()`
**Answer:** b) `plt.title()`

**Q68.** The marker 'r+' in matplotlib means:
**Answer:** red plus signs

**Q69.** To show a plot, we use:
**Answer:** `plt.show()`

---

## 🔧 Advanced Data Processing

### **Missing Values Handling Questions**

**Q70.** Which method fills missing values with median?
a) `fillna(mean())`  b) `fillna(median())`  c) `fillna(mode())`  d) `fillna(0)`
**Answer:** b) `fillna(median())`

**Q71.** To check missing values in a dataset, use:
**Answer:** `isnull().sum()`

**Q72.** The `dropna(how='any')` function:
a) Drops columns  b) Drops rows with any missing value  c) Fills missing values  d) Counts missing values
**Answer:** b) Drops rows with any missing value

**Q73.** For categorical data, missing values are usually filled with:
a) Mean  b) Median  c) Mode  d) Zero
**Answer:** c) Mode

**Q74.** Seaborn's _______ function helps analyze data distribution before imputation.
**Answer:** histplot

**Q75.** Which is NOT a missing value handling technique?
a) Imputation  b) Deletion  c) Transformation  d) Normalization
**Answer:** d) Normalization

### **Stock Price Prediction Questions**

**Q76.** Which library is used for downloading stock data?
a) pandas  b) yfinance  c) numpy  d) matplotlib
**Answer:** b) yfinance

**Q77.** Stock data typically includes which features?
**Answer:** Open, High, Low, Close, Volume

**Q78.** The stock tickers for Apple and Microsoft are:
**Answer:** AAPL, MSFT

**Q79.** To download 10 years of stock data, the period parameter is:
**Answer:** "10y"

**Q80.** Stock data is usually saved in _______ format.
**Answer:** CSV

### **Web Scraping & NLP Questions**

**Q81.** Which library is used for HTML parsing in web scraping?
a) requests  b) BeautifulSoup  c) pandas  d) numpy
**Answer:** b) BeautifulSoup

**Q82.** For sentiment analysis, the _______ analyzer is used.
**Answer:** VADER

**Q83.** To make HTTP requests in Python, we use:
**Answer:** requests

**Q84.** BeautifulSoup's `find_all()` method is used to:
a) Download data  b) Find all matching HTML elements  c) Parse JSON  d) Create requests
**Answer:** b) Find all matching HTML elements

**Q85.** NLTK stands for:
**Answer:** Natural Language Toolkit

**Q86.** The Mediastack API is used for:
a) Stock data  b) News data  c) Image data  d) Social media data
**Answer:** b) News data

---

## 📈 Model Evaluation

### **Evaluation Metrics Questions**

**Q87.** The confusion matrix is used for:
a) Regression  b) Classification  c) Clustering  d) Feature selection
**Answer:** b) Classification

**Q88.** In a confusion matrix, diagonal elements represent:
**Answer:** correct predictions

**Q89.** The `.score()` method returns:
**Answer:** accuracy

**Q90.** Which library provides `classification_report`?
a) pandas  b) numpy  c) sklearn  d) matplotlib
**Answer:** c) sklearn

**Q91.** Cross-validation uses _______ folds typically.
**Answer:** 5

**Q92.** To save a trained model, we use:
**Answer:** pickle

**Q93.** Overfitting occurs when training accuracy is _______ than test accuracy.
**Answer:** higher

---

## 🔧 Libraries & Implementation

### **Library Questions**

**Q94.** Which library is used for deep learning in your labs?
a) scikit-learn  b) TensorFlow  c) PyTorch  d) Theano
**Answer:** b) TensorFlow

**Q95.** `matplotlib.pyplot` is imported as:
**Answer:** plt

**Q96.** The `Sequential` model is from which library?
**Answer:** Keras

**Q97.** For creating heatmaps, which library is best?
a) matplotlib  b) seaborn  c) plotly  d) bokeh
**Answer:** b) seaborn

**Q98.** The `fit()` method is used to:
**Answer:** train

**Q99.** The `predict()` method is used to:
**Answer:** forecast / predict

---

## 🎯 Algorithm Selection

### **When to Use Questions**

**Q100.** For predicting house prices, use:
a) KNN  b) K-Means  c) Linear Regression  d) SVM
**Answer:** c) Linear Regression

**Q101.** For email spam detection, use:
a) Linear Regression  b) Logistic Regression  c) K-Means  d) PCA
**Answer:** b) Logistic Regression

**Q102.** For customer segmentation, use:
a) Linear Regression  b) SVM  c) K-Means  d) Logistic Regression
**Answer:** c) K-Means

**Q103.** For image classification with large datasets, use:
a) Linear Regression  b) KNN  c) K-Means  d) CNN
**Answer:** d) CNN

**Q104.** For small datasets with complex boundaries, use:
**Answer:** SVM

**Q105.** For time series stock prediction, use:
a) K-Means  b) Linear Regression  c) CNN  d) Logistic Regression
**Answer:** b) Linear Regression

---

## 📊 Dataset-Specific Questions

### **Dataset Questions**

**Q106.** The Iris dataset contains _______ species of flowers.
**Answer:** 3

**Q107.** In the car price dataset, which factors affect the selling price?
**Answer:** Mileage, Age

**Q108.** The placement dataset predicts whether a student gets:
**Answer:** placed

**Q109.** Fashion MNIST contains images of:
**Answer:** clothing

**Q110.** CIFAR-10 contains images of:
**Answer:** objects/animals

**Q111.** The income clustering dataset has features:
**Answer:** Age, Income

**Q112.** Canada income prediction uses _______ to predict income.
**Answer:** year

**Q113.** The handwritten digits dataset classifies digits from _______ to _______.
**Answer:** 0, 9

**Q114.** Stock data includes which price types?
**Answer:** Open, High, Low, Close

**Q115.** CNN news scraping extracts:
**Answer:** headlines, text

---

## ⚡ Quick Facts (One-Word Answers)

**Q116.** Default test_size in train_test_split: **0.25**

**Q117.** Number of epochs in Fashion MNIST training: **5**

**Q118.** Batch size used in neural network training: **50**

**Q119.** K value used in Iris KNN classification: **11**

**Q120.** Number of clusters in income K-Means: **3**

**Q121.** Hidden layer neurons in Fashion MNIST: **100**

**Q122.** Maximum pixel value before normalization: **255**

**Q123.** Validation split used in neural networks: **0.2**

**Q124.** File extension for saving models: **pkl**

**Q125.** Default C value in SVM: **1**

**Q126.** CIFAR-10 image dimensions: **32×32×3**

**Q127.** CNN Conv2D default filters: **64**

**Q128.** Stock data time period: **10y**

**Q129.** Missing value imputation method: **median**

**Q130.** Matplotlib import alias: **plt**

---

## 🎓 Conceptual Questions

**Q131.** Supervised learning requires:
a) Only input data  b) Only output data  c) Both input and output data  d) Neither
**Answer:** c) Both input and output data

**Q132.** Unsupervised learning finds:
**Answer:** patterns

**Q133.** CNN is better than ANN for:
a) Text data  b) Image data  c) Numerical data  d) All data
**Answer:** b) Image data

**Q134.** Feature scaling is most important for:
a) Tree-based models  b) Distance-based models  c) Linear models  d) All models
**Answer:** b) Distance-based models

**Q135.** Web scraping is used for:
a) Model training  b) Data collection  c) Visualization  d) Evaluation
**Answer:** b) Data collection

**Q136.** Sentiment analysis determines:
**Answer:** emotion/opinion

**Q137.** Time series data is used for:
**Answer:** forecasting

**Q138.** Cross-validation provides more _______ estimates.
**Answer:** reliable

**Q139.** Data visualization helps in:
**Answer:** understanding

**Q140.** The goal of machine learning is:
**Answer:** generalization

---

## 🎯 Final Tips for Quiz

### **Most Likely Question Types:**
- **Algorithm identification** (Which algorithm for which problem?)
- **Parameter names** (What does C control in SVM?)
- **Function names** (What loads CSV files?)
- **Dataset characteristics** (How many classes in CIFAR-10?)
- **Library functions** (Which library for web scraping?)
- **Missing value techniques** (fillna vs dropna)
- **Visualization types** (plot vs scatter vs bar)

### **New One-Word Answer Patterns:**
- **CNN concepts**: filters, kernels, padding, strides
- **Visualization**: plot, scatter, bar, pie, show
- **Data processing**: fillna, dropna, median, mode
- **Web scraping**: requests, BeautifulSoup, find_all
- **Stock data**: yfinance, AAPL, MSFT, CSV
- **File formats**: pkl, csv, json

### **High-Priority Topics for Review:**
1. **CNN vs ANN differences** and when to use each
2. **Missing value handling** techniques and when to use them
3. **Matplotlib plot types** and their functions
4. **Stock data features** and yfinance usage
5. **Web scraping workflow** and libraries
6. **Dataset characteristics** (sizes, classes, features)

**Total Questions: 140** (Expanded from 100 to cover all new topics)

**Good luck with your quiz!** 🚀📚🎯
