#1
import numpy as np 
import torch
tensor = np.array([0,1, 2, 3, 4, 5, 6, 7, 8, 9])
print(tensor)
elementos = tensor[2:5] 
print("Elementos seleccionados:", elementos)

#2
print("----------EJERCICIO 2----------")
tensor2d = np.random.randint(0,9, size=(3, 3))
print("Tensor 2D:",tensor2d)
elementos2d = tensor2d[1, 2]
print("Elemento de la segunda fila y tercera columna:", elementos2d)

#3
print("----------EJERCICIO 3----------")
tensor3d = np.random.randint(10, size=(4, 4))
print("Tensor 3D:",tensor3d)
elementos3d = tensor3d[0]

print("Primer plano del tensor 3D:", elementos3d)


#4
print("----------EJERCICIO 4----------")
secuenciales = np.arange(24).reshape(2, 3, 4)
print("Tensor 3D:",secuenciales)
elementos_secuenciales = secuenciales[1,2,3]
print("Elemento en la posición (1, 2, 3):", elementos_secuenciales)

#5
print("----------EJERCICIO 5----------")
array_range = np.arange(1, 26).reshape(5, 5)
print("Array 5x5:",array_range)
array_range[1:4, 1:4] = 0
print("Array con submatriz central reemplazada por ceros:", array_range)

#6
print("----------EJERCICIO 6----------")

tensor = np.random.randint(100, size=(10))
print("Tensor 1D:",tensor)
ordenado = tensor[::-1]
print("Tensor ordenado:", ordenado)

#7 
print("----------EJERCICIO 7----------")
tensor = torch.rand((2,3,4,5))
print("Tensor :",tensor)
print(tensor[(tensor% 2 == 0) & (tensor% 3 == 0)])