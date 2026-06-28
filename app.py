import joblib
from flask import Flask,request,render_template
app=Flask(__name__)
model=joblib.load("model.pkl")
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/predict",methods=["POST"])
def predict():
    pregnancies=float(request.form["pregnancies"])
    glucose=float(request.form["glucose"])
    bloodpressure=float(request.form["bloodpressure"])
    skinthickness=float(request.form["skinthickness"])
    insulin=float(request.form["insulin"])
    bmi=float(request.form["bmi"])
    dpf=float(request.form["dpf"])
    age=float(request.form["age"])
    prediction=model.predict([[pregnancies,glucose,bloodpressure,skinthickness,insulin,bmi,dpf,age]])
    if prediction[0]==1:
        result="DIABETIC"
    else:
        result="NON-DIABETIC"
    return render_template("index.html",result=result)
if __name__=="__main__":
    app.run(debug=True)
