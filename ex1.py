from pycm import ConfusionMatrix 
import matplotlib.pyplot as plt
cf ={
    "Apple":{"Apple":92,"Orange":0,"Mango":1},
    "Orange":{"Apple":0,"Orange":94,"Mango":2},
    "Mango":{"Apple":1,"Orange":100,"Mango":3}
}

confusion_matrix=ConfusionMatrix(matrix=cf)
print(confusion_matrix)

confusion_matrix.plot()
plt.show()