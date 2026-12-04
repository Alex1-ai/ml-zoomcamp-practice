from flask import Flask
from flask import request
from flask import jsonify

from predict import predict

app = Flask("churn")




@app.route("/predict", methods=["POST"])
def churn():
    customer = request.get_json()





    prediction = predict(customer)

    churn = prediction >= 0.5

    result = {
        "churn_probability": float(prediction),
        "churn": bool(churn)
    }


    return jsonify(result)


# In[177]:




if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=9696)
