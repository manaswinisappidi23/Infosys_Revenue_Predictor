import pickle

model = pickle.load(open("infosys_model.pkl", "rb"))

next_quarter = [[13]]

prediction = model.predict(next_quarter)

print("Predicted Revenue for Next Quarter:")
print(round(prediction[0], 2), "Crores")