#!/usr/bin/env python
# coding: utf-8

# ## Churn Prediction

# ## Churn Prediction

# In[1]:
import random

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.metrics import mutual_info_score
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression

from collections import Counter
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import auc

from sklearn.model_selection import KFold
# In[2]:


data = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"


# In[3]:


get_ipython().system('wget $data -O churn-prediction-data.csv')


# In[4]:

print("""
************************************************************
*                Exploring and Training the data           *
************************************************************ 

""")
df = pd.read_csv("churn-prediction-data.csv")


# In[5]:


df.head()


# In[6]:


df.info()


# In[7]:


df.head().T


# In[8]:


df.columns = df.columns.str.lower().str.replace(' ','_')

categorical_columns = list(df.dtypes[df.dtypes == 'str'].index)
# categorical_columns
for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ','_')


# In[9]:


df.head().T


# In[10]:


df.dtypes


# In[11]:


tc = pd.to_numeric(df.totalcharges, errors='coerce')


# In[12]:


df[tc.isnull()][['customerid', 'totalcharges']]


# In[13]:


df.totalcharges = pd.to_numeric(df.totalcharges, errors='coerce')


# In[14]:


df.totalcharges = df.totalcharges.fillna(0)


# In[15]:


print("Describing the data ",df.info())


# In[16]:


df.churn.head()


# In[17]:


df.churn = (df.churn == 'yes').astype(int)


# In[18]:


df.churn.head()


# ## 3.3 Setting up the validation framework
# * Perform the train/validation/test split with Scikit-Learn

# In[19]:





# In[20]:

print("""
    Splitting data into train, test and validation set
""")
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)


# In[21]:


len(df_train), len(df_val), len(df_test)


# In[22]:


df_train


# In[23]:


df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)


# In[24]:


df_train.head()


# In[25]:


y_train = df_train.churn.values
y_val = df_val.churn.values
y_test = df_test.churn.values

del df_train['churn']
del df_val['churn']
del df_test['churn']


# ## 3.4 EDA
# * Check missing values
# * Look at the target variable (churn)
# * Look at numerical and categorical variables

# In[26]:


df_full_train


# In[27]:


df_full_train = df_full_train.reset_index(drop=True)


# In[28]:


df_full_train.isnull().sum()


# In[29]:


df_full_train.churn.value_counts(normalize=True)


# In[30]:


df_full_train.churn.mean()


# In[31]:


numerical = ['tenure', 'monthlycharges', 'totalcharges']


# In[32]:


categorical = [
    'gender',
    'seniorcitizen',
    'partner',
    'dependents',
    'phoneservice',
    'multiplelines',
    'internetservice',
    'onlinesecurity',
    'onlinebackup',
    'deviceprotection',
    'techsupport',
    'streamingtv',
    'streamingmovies',
    'contract',
    'paperlessbilling',
    'paymentmethod',
]


# In[33]:


df_full_train[categorical].nunique()


# ## 3.5 Feature importance: Churn rate and risk ratio
# Feature importance analysis (part of EDA) - identifying which features affect our target variable
# 
# * Churn rate
# * Risk ratio
# * Mutual information - later

# ### Churn rate

# In[34]:


df_full_train.head()


# In[35]:


churn_female = df_full_train[df_full_train.gender == 'female'].churn.mean()
churn_female


# In[36]:


churn_male = df_full_train[df_full_train.gender == 'male'].churn.mean()
churn_male


# In[37]:


global_churn = df_full_train.churn.mean()
global_churn


# In[38]:


global_churn - churn_female


# In[39]:


global_churn - churn_male


# In[40]:


df_full_train.partner.value_counts()


# In[41]:


churn_partner = df_full_train[df_full_train.partner == 'yes'].churn.mean()
churn_partner


# ## Difference
# * If less than 0 more likely to churn
# * If greater than 0 less likely to churn

# In[42]:


global_churn - churn_partner


# In[43]:


churn_no_partner = df_full_train[df_full_train.partner == 'no'].churn.mean()
churn_no_partner


# In[44]:


global_churn - churn_no_partner


# ## Risk Ratio
# 
# * If result is greater than 1 they are likely to churn 
# * less than 1 they will not churn

# In[45]:


churn_no_partner / global_churn


# In[46]:


churn_partner / global_churn  


# In[47]:





# SELECT gender, AVG(churn), AVG(churn) - global_chun AS diff,
# AVG(churn)/ global_churn AS risk
# FROM
#   data
# GROUP BY
#    gender

# In[48]:


for c in categorical:
    print(c)
    df_group = df_full_train.groupby(c).churn.agg(['mean', 'count'])
    df_group['diff'] = df_group['mean'] - global_churn
    df_group['risk'] = df_group['mean'] / global_churn
    display(df_group)
    print(df_group)
    print()
    print()


# ## 3.6 Feature importance: Mutual information
# 
# Mutual information - concept from information theory, it tells us how much we can learn about one variable if we know the value of another
# 
# https://en.wikipedia.org/wiki/Mutual_information

# In[49]:




# In[50]:


mutual_info_score(df_full_train.churn, df_full_train.contract)


# In[51]:


mutual_info_score(df_full_train.gender, df_full_train.churn)


# In[52]:


mutual_info_score(df_full_train.contract, df_full_train.churn)


# In[53]:


mutual_info_score(df_full_train.partner, df_full_train.churn)


# In[54]:


def mutual_info_churn_score(series):
    return mutual_info_score(series, df_full_train.churn)


# In[55]:


mi = df_full_train[categorical].apply(mutual_info_churn_score)
mi.sort_values(ascending=False)


# ## 3.7 Feature importance: Correlation
# How about numerical columns?
# 
# Correlation coefficient - https://en.wikipedia.org/wiki/Pearson_correlation_coefficient

# In[56]:


df_full_train.tenure.max()


# In[57]:


df_full_train[numerical].corrwith(df_full_train.churn).abs()


# In[58]:


df_full_train[df_full_train.tenure <= 2].churn.mean()


# In[59]:


df_full_train[(df_full_train.tenure > 2) & (df_full_train.tenure <= 12)].churn.mean()


# In[60]:


df_full_train[df_full_train.tenure > 12].churn.mean()


# In[61]:


df_full_train[df_full_train.monthlycharges <= 20].churn.mean()


# In[62]:


df_full_train[(df_full_train.monthlycharges > 20) & (df_full_train.monthlycharges <= 50)].churn.mean()


# In[63]:


df_full_train[df_full_train.monthlycharges > 50].churn.mean()


# ## 3.8 One-hot encoding
# Use Scikit-Learn to encode categorical features

# In[64]:





# In[65]:


print("categorical :",categorical)


# In[66]:


dv = DictVectorizer(sparse=False)

train_dict = df_train[categorical + numerical].to_dict(orient='records')
X_train = dv.fit_transform(train_dict)

val_dict = df_val[categorical + numerical].to_dict(orient='records')
X_val = dv.transform(val_dict)


# ## 3.9 Logistic regression
# * Binary classification
# * Linear vs logistic regression

# In[67]:


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# In[68]:


z = np.linspace(-7, 7, 51)


# In[69]:


sigmoid(10000)


# In[70]:


plt.plot(z, sigmoid(z))


# In[71]:


def linear_regression(xi):
    result = w0

    for j in range(len(w)):
        result = result + xi[j] * w[j]

    return result


# In[72]:


def logistic_regression(xi):
    score = w0

    for j in range(len(w)):
        score = score + xi[j] * w[j]

    result = sigmoid(score)
    return result 


# ## 3.10 Training logistic regression with Scikit-Learn
# * Train a model with Scikit-Learn
# * Apply it to the validation dataset
# * Calculate the accuracy

# In[73]:




# In[74]:
print("Traning the model .......")

model = LogisticRegression(solver='lbfgs')
# solver='lbfgs' is the default solver in newer version of sklearn
# for older versions, you need to specify it explicitly
model.fit(X_train, y_train)


# In[75]:


model.intercept_[0]


# In[76]:


model.coef_[0].round(3)


# In[77]:


y_pred = model.predict_proba(X_val)[:, 1]


# In[78]:


churn_decision = (y_pred >= 0.5)


# In[79]:


(y_val == churn_decision).mean()


# In[80]:


df_pred = pd.DataFrame()
df_pred['probability'] = y_pred
df_pred['prediction'] = churn_decision.astype(int)
df_pred['actual'] = y_val


# In[81]:


df_pred['correct'] = df_pred.prediction == df_pred.actual


# In[82]:


df_pred.correct.mean()


# In[83]:


churn_decision.astype(int)


# ## 3.11 Model interpretation
# * Look at the coefficients
# * Train a smaller model with fewer features

# In[84]:


a = [1, 2, 3, 4]
b = 'abcd'


# In[85]:


dict(zip(a, b))


# In[86]:


dict(zip(dv.get_feature_names_out(), model.coef_[0].round(3)))


# In[87]:


small = ['contract', 'tenure', 'monthlycharges']


# In[88]:


df_train[small].iloc[:10].to_dict(orient='records')


# In[89]:


dicts_train_small = df_train[small].to_dict(orient='records')
dicts_val_small = df_val[small].to_dict(orient='records')


# In[90]:


dv_small = DictVectorizer(sparse=False)
dv_small.fit(dicts_train_small)


# In[91]:


dv_small.get_feature_names_out()


# In[92]:


X_train_small = dv_small.transform(dicts_train_small)


# In[93]:


model_small = LogisticRegression(solver='lbfgs')
model_small.fit(X_train_small, y_train)


# In[94]:


w0 = model_small.intercept_[0]
w0


# In[95]:


w = model_small.coef_[0]
w.round(3)


# In[96]:


dict(zip(dv_small.get_feature_names_out(), w.round(3)))


# In[97]:


-2.47 + (-0.949) + 30 * 0.027 + 24 * (-0.036)


# In[98]:


sigmoid(_)


# # 3.12 Using the model

# In[99]:


dicts_full_train = df_full_train[categorical + numerical].to_dict(orient='records')


# In[100]:


dv = DictVectorizer(sparse=False)
X_full_train = dv.fit_transform(dicts_full_train)


# In[101]:


y_full_train = df_full_train.churn.values


# In[102]:


model = LogisticRegression(solver='lbfgs')
model.fit(X_full_train, y_full_train)


print("Done with training ......")


# In[103]:

print("Starting some testing......")
dicts_test = df_test[categorical + numerical].to_dict(orient='records')


# In[104]:


X_test = dv.transform(dicts_test)


# In[105]:


y_pred = model.predict_proba(X_test)[:, 1]


# In[106]:


churn_decision = (y_pred >= 0.5)


# In[107]:


(churn_decision == y_test).mean()


# In[108]:


y_test


# In[109]:


customer = dicts_test[-1]
customer


# In[110]:


X_small = dv.transform([customer])


# In[111]:


model.predict_proba(X_small)[0, 1]


# In[112]:


y_test[-1]


# ## 4. Evaluation Metrics for Classification
# In the previous session we trained a model for predicting churn. How do we know if it's good?
# 
# #### 4.1 Evaluation metrics: session overview
# 
# 
# 
# ## 4.2 Accuracy and dummy model
# * Evaluate the model on different thresholds
# * Check the accuracy of dummy baselines

# In[113]:


len(y_val)


# In[114]:


(y_val == churn_decision).mean()


# In[ ]:





# In[115]:


1132/ 1409


# In[116]:





# In[117]:


accuracy_res = accuracy_score(y_val, y_pred >= 0.5)

print(accuracy_res)
# In[118]:


thresholds = np.linspace(0, 1, 21)

scores = []

for t in thresholds:
    score = accuracy_score(y_val, y_pred >= t)
    print('%.2f %.3f' % (t, score))
    scores.append(score)


# In[119]:


plt.plot(thresholds, scores)


# In[120]:




# In[121]:


Counter(y_pred >= 1.0)


# In[122]:


1 - y_val.mean()


# ## 4.3 Confusion table
# Different types of errors and correct decisions
# Arranging them in a table
# 

# In[123]:


actual_positive = (y_val == 1)
actual_negative = (y_val == 0)


# In[124]:


t = 0.5
predict_positive = (y_pred >= t)
predict_negative = (y_pred < t)


# In[125]:


tp = (predict_positive & actual_positive).sum()
tn = (predict_negative & actual_negative).sum()

fp = (predict_positive & actual_negative).sum()
fn = (predict_negative & actual_positive).sum()
print("True Positive ", tp)
print("True Negative ", tn)
print("False Positive ", fp)
print("False Negative ", fn)

# In[126]:


confusion_matrix = np.array([
    [tn, fp],
    [fn, tp]
])
confusion_matrix


# In[127]:


confusion_matrix = np.array([
    [tn, fp],
    [fn, tp]
])
confusion_matrix


# In[128]:


(confusion_matrix / confusion_matrix.sum()).round(2)


# # 4.4 Precision and Recall

# In[129]:


p = tp / (tp + fp)
p


# In[130]:


r = tp / (tp + fn)
r


# ## 4.5 ROC Curves
# #### TPR and FRP

# In[131]:


tpr = tp / (tp + fn)
tpr


# In[132]:


fpr = fp / (fp + tn)
fpr


# In[133]:


scores = []

thresholds = np.linspace(0, 1, 101)

for t in thresholds:
    actual_positive = (y_val == 1)
    actual_negative = (y_val == 0)

    predict_positive = (y_pred >= t)
    predict_negative = (y_pred < t)

    tp = (predict_positive & actual_positive).sum()
    tn = (predict_negative & actual_negative).sum()

    fp = (predict_positive & actual_negative).sum()
    fn = (predict_negative & actual_positive).sum()

    scores.append((t, tp, fp, fn, tn))


# In[134]:


columns = ['threshold', 'tp', 'fp', 'fn', 'tn']
df_scores = pd.DataFrame(scores, columns=columns)

df_scores['tpr'] = df_scores.tp / (df_scores.tp + df_scores.fn)
df_scores['fpr'] = df_scores.fp / (df_scores.fp + df_scores.tn)


# In[135]:


plt.plot(df_scores.threshold, df_scores['tpr'], label='TPR')
plt.plot(df_scores.threshold, df_scores['fpr'], label='FPR')
plt.legend()


# ## Random model

# In[136]:


np.random.seed(1)
y_rand = np.random.uniform(0, 1, size=len(y_val))


# In[137]:


((y_rand >= 0.5) == y_val).mean()


# In[138]:


def tpr_fpr_dataframe(y_val, y_pred):
    scores = []

    thresholds = np.linspace(0, 1, 101)

    for t in thresholds:
        actual_positive = (y_val == 1)
        actual_negative = (y_val == 0)

        predict_positive = (y_pred >= t)
        predict_negative = (y_pred < t)

        tp = (predict_positive & actual_positive).sum()
        tn = (predict_negative & actual_negative).sum()

        fp = (predict_positive & actual_negative).sum()
        fn = (predict_negative & actual_positive).sum()

        scores.append((t, tp, fp, fn, tn))

    columns = ['threshold', 'tp', 'fp', 'fn', 'tn']
    df_scores = pd.DataFrame(scores, columns=columns)

    df_scores['tpr'] = df_scores.tp / (df_scores.tp + df_scores.fn)
    df_scores['fpr'] = df_scores.fp / (df_scores.fp + df_scores.tn)

    return df_scores


# In[139]:


df_rand = tpr_fpr_dataframe(y_val, y_rand)


# In[140]:


plt.plot(df_rand.threshold, df_rand['tpr'], label='TPR')
plt.plot(df_rand.threshold, df_rand['fpr'], label='FPR')
plt.legend()


# ### IDEAL MODEL

# In[141]:


num_neg = (y_val == 0).sum()
num_pos = (y_val == 1).sum()
num_neg, num_pos


# In[142]:


y_ideal = np.repeat([0, 1], [num_neg, num_pos])
y_ideal

y_ideal_pred = np.linspace(0, 1, len(y_val))


# In[143]:


1 - y_val.mean()


# In[144]:


accuracy_score(y_ideal, y_ideal_pred >= 0.726)


# In[145]:


df_ideal = tpr_fpr_dataframe(y_ideal, y_ideal_pred)
df_ideal[::10]


# In[146]:


plt.plot(df_ideal.threshold, df_ideal['tpr'], label='TPR')
plt.plot(df_ideal.threshold, df_ideal['fpr'], label='FPR')
plt.legend()


# Putting everything together

# In[147]:


plt.plot(df_scores.threshold, df_scores['tpr'], label='TPR', color='black')
plt.plot(df_scores.threshold, df_scores['fpr'], label='FPR', color='blue')

plt.plot(df_ideal.threshold, df_ideal['tpr'], label='TPR ideal')
plt.plot(df_ideal.threshold, df_ideal['fpr'], label='FPR ideal')

# plt.plot(df_rand.threshold, df_rand['tpr'], label='TPR random', color='grey')
# plt.plot(df_rand.threshold, df_rand['fpr'], label='FPR random', color='grey')

plt.legend()


# In[148]:


plt.figure(figsize=(5, 5))

plt.plot(df_scores.fpr, df_scores.tpr, label='Model')
plt.plot([0, 1], [0, 1], label='Random', linestyle='--')

plt.xlabel('FPR')
plt.ylabel('TPR')

plt.legend()


# In[149]:





# In[150]:


fpr, tpr, thresholds = roc_curve(y_val, y_pred)


# In[151]:


plt.figure(figsize=(5, 5))

plt.plot(fpr, tpr, label='Model')
plt.plot([0, 1], [0, 1], label='Random', linestyle='--')

plt.xlabel('FPR')
plt.ylabel('TPR')

plt.legend()


# ## 4.6 ROC AUC
# * Area under the ROC curve - useful metric
# * Interpretation of AUC

# In[152]:




# In[153]:


auc(fpr, tpr)


# In[154]:


auc(df_scores.fpr, df_scores.tpr)


# In[155]:


auc(df_ideal.fpr, df_ideal.tpr)


# In[156]:


neg = y_pred[y_val == 0]
pos = y_pred[y_val == 1]


# In[157]:





# In[158]:


n = 100000
success = 0 

for i in range(n):
    pos_ind = random.randint(0, len(pos) - 1)
    neg_ind = random.randint(0, len(neg) - 1)

    if pos[pos_ind] > neg[neg_ind]:
        success = success + 1

success / n


# In[159]:


n = 50000

np.random.seed(1)
pos_ind = np.random.randint(0, len(pos), size=n)
neg_ind = np.random.randint(0, len(neg), size=n)

(pos[pos_ind] > neg[neg_ind]).mean()


# ## 4.7 Cross-Validation
# * Evaluating the same model on different subsets of data
# * Getting the average prediction and the spread within predictions

# In[160]:


def train(df_train, y_train, C=1.0):
    dicts = df_train[categorical + numerical].to_dict(orient='records')

    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(dicts)

    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train, y_train)

    return dv, model


# In[161]:


dv, model = train(df_train, y_train, C=0.001)


# In[162]:


def predict(df, dv, model):
    dicts = df[categorical + numerical].to_dict(orient='records')

    X = dv.transform(dicts)
    y_pred = model.predict_proba(X)[:, 1]

    return y_pred


# In[163]:


y_pred = predict(df_val, dv, model)


# In[164]:





# In[165]:


get_ipython().system('pip install tqdm')


# In[166]:


from tqdm.auto import tqdm


# In[167]:




n_splits = 5

for C in tqdm([0.001, 0.01, 0.1, 0.5, 1, 5, 10]):
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=1)

    scores = []

    for train_idx, val_idx in kfold.split(df_full_train):
        df_train = df_full_train.iloc[train_idx]
        df_val = df_full_train.iloc[val_idx]

        y_train = df_train.churn.values
        y_val = df_val.churn.values

        dv, model = train(df_train, y_train, C=C)
        y_pred = predict(df_val, dv, model)

        auc = roc_auc_score(y_val, y_pred)

        scores.append(auc)

    print('C=%s %.3f +- %.3f' % (C, np.mean(scores), np.std(scores)))


# In[168]:


scores


# In[169]:


dv, model = train(df_full_train, df_full_train.churn.values, C=1.0)
y_pred = predict(df_test, dv, model)

auc = roc_auc_score(y_test, y_pred)
auc


# ## Save model

# In[170]:


import pickle


# In[171]:


output_file = f'model_C={C}.bin'
output_file


# In[172]:


with open(output_file, 'wb') as f_out:
    pickle.dump((dv,model), f_out)


# ## Load Model

# In[ ]:





# In[174]:


import pickle
import sklearn


model_file = 'model_C=10.bin'

with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

dv, model


# In[ ]:


customer = {
    'gender': 'female',
    'seniorcitizen':0,
    'partner': 'yes',
    'dependents': 'no',
    'phoneservice': 'no',
    'multiplelines': 'no_phone_service',
    'internetservice': 'dsl',
    'onlinesecurity': 'no',
    'onlinebackup': 'yes',
    'deviceprotection': 'no',
    'techsupport': 'no',
    'streamingtv': 'no',
    'streamingmovies': 'no',
    'contract': 'month-to-month',
    'paperlessbilling': 'yes',
    'paymentmethod': 'electronic_check',
    'tenure': 1,
    'monthlycharges': 29.85,
    'totalcharges': 29.85
}


# In[175]:


X = dv.transform([customer])
X


# In[177]:


model.predict_proba(X)[0, 1]


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




