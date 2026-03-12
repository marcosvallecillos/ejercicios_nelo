import pandas as pd 
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

df = pd.read_csv('../dataset/insurance_preprocesed.csv') 

from sklearn.model_selection import train_test_split
X = df.copy().drop(['charges'], axis=1)
y= df.copy()['charges']
# Entrenamiento
x_tensor = torch.tensor(X.values, dtype=torch.float32) # se usa el .values pqq torch si sabe convertir a array de numpy si no lo pongo saldria error pqq no sabe convertir dataframes directamente
y_tensor = torch.tensor(y.values, dtype=torch.float32)
# Es to lo q hace es dividir los datos en dos, uno de entrenamiento y otro de prueba
# la funcion train_test_split() divide los datos en 3 partes y se queda el 20% para despues hacer el test y despues del resto se guarda el 20% para validacion
X_train, X_test, y_train, y_test = train_test_split(x_tensor, y_tensor, test_size=0.2, random_state=1) 
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=1) # es 0.25 pqq partimos de 80% ya q el train se quedo con el 20%
#Cogemos el primer elemnto de la matriz, si pusiera 1 obtendria el numero de columnas
print("Filas del dataset de entrenamiento: " + str(X_train.shape[0])) 
print("Filas del dataset de test: " + str(X_test.shape[0]))
print("Filas del dataset de validación: " + str(X_val.shape[0]))


# Definir la red neuronal 
class SimpleRegressionNN(nn.Module):
    def __init__(self):
        super(SimpleRegressionNN,self).__init__()

        self.hidden = nn.Linear(3,5) # 3 entradas / 5 neuronas ocultas
        self.output = nn.Linear(5,1) # 5 neuronas ocultas 1 salida

        self.activation = nn.ReLU()
    
    def forward(self,x):
        #  Transforma los datos y las activa
        x = self.activation(self.hidden(x))
        # Usamos los datos de la activacion para calcular la salida
        x = self.output(x)

        return x


# Crear el modelo
model = SimpleRegressionNN()

#Funcion de perdida y optimacion
criterion = nn.MSELoss

optimizer = optim.Adam(model.parameters(),lr=0.01)
