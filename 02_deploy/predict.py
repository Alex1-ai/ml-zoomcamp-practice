
import pickle
import sklearn


print("""
************************************************************
*             Making Predictions                           *
************************************************************ 

""")

model_file = 'model_C=1.0.bin'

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

print("Customer data to predict ", customer)
# In[175]:


X = dv.transform([customer])
print("transforming the data ",X)


# In[177]:


prediction = model.predict_proba(X)[0, 1]

print("The probability of customer churning ", prediction)