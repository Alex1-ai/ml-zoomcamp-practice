import json
import pickle


model_file = 'model_C=10.bin'

with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

dv, model

def predict(customer):
    X = dv.transform([customer])
    # print("transforming the data ",X)

    prediction = model.predict_proba(X)[0, 1]
    return prediction

def lambda_handler(event, context):
    # TODO implement
    print("Parameters: ",event)
    customer = event['customer']
    prob = predict(customer)

    return {
        'churn_probability': prob,
        'churn': bool(prob >= 0.5)
    }
