# **Diabetes Risk Prediction Using Machine Learning**

## **Overview**
This project aims to develop a simple and effective tool that predicts the risk of diabetes based on user-provided health and lifestyle data. By leveraging a machine learning model, this tool helps users assess their risk levels, encouraging early intervention and promoting healthier lifestyles.

---
## **Members**
1. Zarni NwayOo (MMDT2024.043)
2. Dr Myo Thida (Advisor)

---
## **Motivation**
The motivation for this project is to develop a data science solution using publicly available, credible healthcare data to analyze a common but non-fatal disease with the potential for long-term health complications. Additionally, this project serves as an opportunity to refine my skills in data analysis, processing, and solution development, contributing to my expertise in the field regardless of the practical applicability of the final outcome.

---
## **Features**
- **User-Friendly Interface**: A seamless platform for inputting health data and obtaining risk predictions.
- **Machine Learning Model**: Predicts diabetes risk using a trained model on health-related datasets.
- **Personalized Insights**: Provides feedback on potential risk factors and suggestions for lifestyle improvements.
- **Educational Resources**: Offers users tips and resources on diabetes prevention.

---
## **Use Cases**
- **Early Detection**: Assists individuals in identifying potential diabetes risks before symptoms occur.
- **Health Monitoring**: Encourages regular health check-ins and awareness of risk factors.
- **Healthcare Assistance**: Supports healthcare providers by pre-screening individuals for diabetes risk.

---
## **Data Information**

The dataset used in this project is obtained from the CDC's Behavioral Risk Factor Surveillance System (BRFSS) survey, which is conducted annually and contains extensive health-related information.

For this project, I utilized the 2023 BRFSS survey dataset, which can be downloaded from the following link: [CDC BRFSS 2023 Data.](https://www.cdc.gov/brfss/annual_data/annual_2023.html)

The dataset consists of 350 columns and 433,323 rows. Detailed information about the survey data, including variable definitions and labeling conventions, is available in the official codebook, which can be accessed here: [CDC BRFSS 2023 Codebook.](https://www.cdc.gov/brfss/annual_data/2023/zip/codebook23_llcp-v2-508.zip)

The dataset is semi-processed and follows a unique labeling system. Using the codebook, we can interpret and understand the variables included in the survey.

---
## **Data Selection**

Using the codebook, I thoroughly reviewed the dataset to identify the most relevant features for this project. Since the codebook clearly defines the purpose and expected values of each column, I was able to efficiently select the features that would be most useful for training the machine learning models. Below are the initial set of selected features, which I have preliminarily analyzed and documented within the dataset.

### Demographics
| No | Variable  | Code         | Details                                   |
|----|-----------|------------|-------------------------------------------|
| 1 | AGE       | _AGE_G      | no missing data, same length, 6 categories |
| 2 | SEX       | _SEX        | no missing data, same length, 2 categories, binary |
| 3 | RACE      | _IMPRACE    | no missing data, same length, 6 categories |
| 4 | EDUCATION | _EDUCAG     | 2,325 missing data, same length, 5 categories (9 as don't know/not sure/missing data) |
| 5 | INCOME    | _INCOMG1    | 86,623 missing data, same length, 8 categories (9 as don't know/not sure/missing data)|

### Body Condition
| No | Variable | Code       | Details                                            |
|----|----------|-----------|----------------------------------------------------|
| 6 | BMI      | _BMI5CAT  | 40,535 missing data, same length, 4 categories            |
| 7 | WEIGHT   | WTKG3     | 34,151 missing data, same length (in KG, 2 decimal places) |
| 8 | HEIGHT   | HTIN4     | 27,999 missing data, same length (in inches)              |

### Lifestyle
| No | Variable             | Code         | Details                     |
|----|----------------------|-------------|-----------------------------|
| 9 | EXERCISE            | _TOTINDA     | 1,251 missing data, same length, 3 categories (9 as don't know/refused/missing), binary |
| 10 | EXERCISE FREQUENCY   | EXEROFT1     | 110,282 missing data, same length  |
| 11 | ALCOHOL CONSUMPTION | ALCDAY4 | 25,444 + 2,711 + 1,785 missing data, same length, 5 categories (777 as don't know/not sure, 999 as refused) |
| 12 | SMOKE STATUS | _RFSMOK3 | 23,062 missing data, same length, binary |

### Current Health Condition
| No | Variable              | Code          | Details               |
|----|-----------------------|---------------|-----------------------|
| 13 | HIGH BLOOD PRESSURE | _RFHYPE6 | 1,919 missing data, same length, binary |
| 14 | HIGH CHOLESTEROL | _RFCHOL3 | 51,811 + 3,273 missing data, same length, 3 categories (9 as not sure/don't know/refused), binary |
| 15 | HEART DISEASE | _MICHD | 4,585 missing data, same length, 2 categories, binary |
| 16 | KIDNEY DISEASE | CHCKDNY2 | 3 + 1,622 + 267 missing data, same length, 4 categories (7 as don't know/not sure, 9 as refused), binary |

### Healthcare Access & Monitoring
| No | Variable              | Code          | Details               |
|----|-----------------------|---------------|-----------------------|
| 17 | LAST BLOOD SUGAR TEST | PDIABTS1      | 267,074 + 11,324 + 220 missing data, same length, 9 categories (7 as don't know/not sure, 9 as refused) |
| 18 | HbA1c TEST            | CHKHEMO3      | 409,063 + 1,333 + 109 missing data, same length, 5 categories (7 as don't know/not sure, 9 as refused) |
| 19 | EYE EXAM              | EYEEXAM1      | 409,070 + 571 + 33 missing data, same length, 7 categories (7 as don't know/not sure, 9 as refused) |
| 20 | EYE PHOTO             | DIABEYE1      | 409,079 + 2,972 + 23 missing data, same length, 7 categories (7 as don't know/not sure, 9 as refused) |
| 21 | DIABETES EDU          | DIABEDU1      | 409,083 + 1,113 + 64 missing data, same length, 9 categories (7 as don't know/not sure, 9 as refused) |

### Diabetes Conditions
| No | Variable              | Code          | Details               |
|----|-----------------------|---------------|-----------------------|
| 22 | PRE-DIABETES          | PREDIAB2      | 267,171 + 823 + 139 missing data, same length, 5 categories (7 as don't know/not sure, 9 as refused) |
| 23 | DIABETES AGE          | DIABAGE4      | 373,537 + 4,284 + 283 missing data, same length, continuous data with (98 as don't know/not sure, 99 category as refused) |
| 24 | DIABETES TYPE         | DIABTYPE      | 409,048 + 2,199 + 49 missing data, same length, 4 categories (7 as don't know/not sure, 9 as refused) |
| 25 | TAKING INSULIN        | INSULIN1      | 409,055 + 101 + 18 missing data, same length, 4 categories (7 as don't know/not sure, 9 as refused) |

### Target
| Variable              | Code          | Details               |
|-----------------------|---------------|-----------------------|
| DIABETES              | DIABETE4      | 5 missing data, same length, 6 categories |

---
## **Data Preprocessing**

1. Once the 25 features and 1 target variable were selected, I created a new dataframe and exported it as a CSV file to allow easier access without the need to load the large original dataset.

2. The dataframe column names were converted into more readable formats.
3. I then analyzed the dataframe for missing values and found that columns under the **Healthcare Access & Monitoring** and **Diabetes Conditions** groups had missing values ranging from approximately 60% to 95%. Since these columns were not crucial for determining diabetes risk and contained a high percentage of missing data, I decided to drop them to improve model training.
4. At this stage, only **14 features + 1 target variable** remained.
5. Missing values coded as "Don't know" or similar responses were consolidated to prepare for further missing value handling.
6. Columns with more than **20% missing values** were dropped.
7. The remaining categorical features were cleaned and properly label-encoded according to the codebook, ensuring that the entire dataframe contained only categorical data.

---
## **Data Visualization**
I plotted a bar graph of the target variable's (diabetes status) data distribution to assess the next steps and discovered that the dataset is highly imbalanced.

![imbalance_data](img/bar_target.png "Imbalance Data")

---
## **Data Preparation**
- Due to the imbalanced dataset, I decided to use **SMOTE** for oversampling to balance the data.

- I selected a combination of models for training: **Logistic Regression** and **KNN** for distance-based methods, and **Decision Tree, Random Forest, XGBoost, and LightGBM** for tree-based approaches, as these models are commonly used for similar classification tasks.
- For **tree-based models**, I used the cleaned dataframe with **12 features** as these models can handle categorical data directly.
- For **distance-based models**, I applied **one-hot encoding** to specific categorical columns to ensure proper training.
- I performed a **70/30 train-test split** to evaluate model performance on unseen data. On the training set, I applied **SMOTE** to balance the class distribution, ensuring that models do not become biased toward the majority class. Additionally, I standardized the one-hot encoded features using a **Standard Scaler** to normalize feature values, which is essential for distance-based models like **KNN** and **Logistic Regression** to perform optimally.

---
## **Training Results & Evaluation**

| Model                         | Class | Accuracy | Precision | Recall | F1-Score |
|--------------------------------|-------|----------|-----------|--------|----------|
| Decision Tree                 | 0     | 0.70     | 0.95      | 0.69   | 0.80     |
|                                | 1     |          | 0.28      | 0.75   | 0.41     |
| Decision Tree (One-Hot Encoded)| 0     | 0.71     | 0.94      | 0.71   | 0.81     |
|                                | 1     |          | 0.29      | 0.72   | 0.41     |
| Random Forest                 | 0     | 0.71     | 0.93      | 0.72   | 0.81     |
|                                | 1     |          | 0.28      | 0.68   | 0.39     |
| XGBoost                       | 0     | 0.59     | `0.97`      | 0.54   | 0.69     |
|                                | 1     |          | 0.24      | `0.89`   | 0.37     |
| LightGBM                      | 0     | 0.70     | 0.95      | 0.69   | 0.80     |
|                                | 1     |          | 0.29      | 0.77   | `0.42`     |
| Decision Tree (Tuned)          | 0     | 0.71     | 0.94      | 0.71   | 0.81     |
|                                | 1     |          | 0.28      | 0.70   | 0.40     |
| XGBoost (RandomSearch)        | 0     | 0.60     | 0.95      | 0.56   | 0.71     |
|                                | 1     |          | 0.23      | 0.83   | 0.36     |
| Logistic Regression           | 0     | 0.71     | 0.95      | 0.70   | 0.81     |
|                                | 1     |          | 0.29      | 0.76   | `0.42`     |
| KNN                           | 0     | `0.84`     | 0.89      | `0.93`   | `0.91`     |
|                                | 1     |          | `0.36`      | 0.25   | 0.29     |

From the table, we can see that **KNN achieved the highest overall accuracy**. However, none of the models performed exceptionally well, as there are significant differences between precision and recall across classes. In particular, **class 1 consistently has very low precision** across all model evaluations, indicating poor performance in correctly identifying positive cases.

After discussing the issue with my supervisor, I explored several potential improvements, including:
1. Adjusting the train-test split.
2. Hyperparameter tuning.
3. Experimenting with different **SMOTE variations** and applying multiple layers of SMOTE to balance the dataset.

However, none of these approaches led to a significant improvement in model performance. The one area I have yet to explore is **trying different encoding methods**, which might be my next step for further optimization. As it stands now, this appears to be the best performance achievable with the current approach.

---
## **Findings**

From the **tree-based models**, I analyzed feature importance and found that **high blood pressure** plays a significant role in determining diabetes risk.

![Feature Importance](img/fimp_dt.png "Feature Importance")

Additionally, the **SHAP summary plot** highlights the features that have a positive or negative impact on the model's predictions.

![SHAP Summary](img/shap_xgb.png "SHAP")

Perhaps I should consider **tweaking these features** when further optimizing the models to improve performance.

---
## **Deployment**

After training multiple models, I wanted to integrate AI into a **real-world application**, as I believe that models are only valuable when they have practical use.

To begin, I created a prototype using **Streamlit**, which allowed for quick deployment with minimal coding and enabled easy testing by multiple users.

Once the prototype was functional, I took the time to develop a **full-stack application** with **Flask** as the backend and **React.js + TailwindCSS** as the frontend for a more robust and scalable solution.

You can access the **Streamlit prototype** here: [Diabetic Doctor](https://diabetic-doctor-zno.streamlit.app/)

You can access the **full-stack application** here: [ML Doctor](https://ml-doctor-frontend.onrender.com/)

The github repo for application can be found here: [ML Doctor Repo](https://github.com/znwayoo/ml-doctor)

**Note**: Since the backend for full-stack application is hosted on free server of Render.com, it will take a few minutes to load the backend functions especially the diabetes prediction app.

---
## **Conclusion**

This project set out to explore whether machine learning could help assess diabetes risk using publicly available health data. While the results show promise, it's important to acknowledge both the strengths and limitations of our approach.

### Key Takeaways:
- **Understanding Risk Factors**: Our analysis identified key health indicators linked to diabetes risk. While these associations align with existing medical knowledge, correlation does not imply causation, and the model's predictions should be interpreted with caution. This highlights the potential of data-driven insights but also the need for expert validation.

- **Model Performance**: Different machine learning models provided varying levels of accuracy and interpretability. Some models performed well in classification, but no model is perfect, and the predictions should not replace medical advice. This underscores the balance between predictive power and real-world applicability.

- **Practical Applications**: In theory, such models could assist in early risk assessment, helping individuals become more aware of potential health risks. However, without clinical validation and continuous refinement, these predictions remain only one piece of the puzzle rather than a definitive diagnostic tool.

- **Future Improvements**: Expanding the dataset, improving feature selection, and exploring more advanced modeling techniques could lead to more reliable predictions. Deploying this as a web application could make the insights more accessible, but the ethical implications and user responsibility must also be considered.

Ultimately, this project demonstrates that machine learning can provide meaningful insights into diabetes risk, but it is not a substitute for professional medical assessment. Instead, it serves as a step toward understanding how data science can support, rather than replace, human expertise in healthcare.
