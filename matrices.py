import numpy as np
#1
matriz = np.array([[7, 22], [15, 46], [9, 11]])  
print(matriz)

print("Forma",matriz.shape)
print("Numero dimensiones",matriz.ndim)
print("Tipo de dato",matriz.dtype)

#2
print("\n")

print("========EJERCICIO 2=======")
print("\n")

zeros = np.zeros((3, 3))
print("Matriz con todos los elementos a cero:")
print(zeros)
print("\n")

print("Matriz con todos los elementos a uno:")
ones = np.ones((2, 2))
print(ones)
print("\n")
print("Matriz con números aleatorios:")
aleatorios = np.random.random((4, 3))
print(aleatorios)
#3
print("\n")

print("========EJERCICIO 3=======")

matriz = np.array([[7,22],[15,46],[9,11]])
elemento = matriz[0,1] 
ultimo_elemento = matriz[0,-1]
print(elemento)
print(ultimo_elemento)
#4
print("\n")

print("========EJERCICIO 4=======")
print(matriz)
print("Mostrando las filas 1 y 2",matriz[1:3])
print("Mostrando primera columna de las dos primeras filas",matriz[0:2,0])
#5
print("\n")
print("========EJERCICIO 5=======")

matriz = np.random.randint(1,10, size=(3,4))
print(matriz)
print(matriz[matriz<5])
#6
print("\n")
print("========EJERCICIO 6=======")
matriz = np.random.randint(1,12, size=(2,6))
print("Matriz original",matriz)
new_matriz = matriz.reshape(3,4)
print("Matriz remoleada",new_matriz)
#7
print("\n")
print("========EJERCICIO 7=======")

matriz_a = np.array([[7, 22], [15, 46]])
matriz_b = np.array([[1, 1], [1, 1]])

suma = matriz_a + matriz_b
print("Suma de matrices: ")
print(suma)
print("\n")

resta = matriz_a - matriz_b
print("Resta de matrices: ")
print(resta)
multi = matriz_a * matriz_b
print("Multiplicacion de matrices: ")
print(multi)
#8
print("\n")
print("========EJERCICIO 8=======")

matriz = np.random.randint(1,10,size=(3,4))
resultado = matriz[(matriz > 2) & (matriz < 7)]
print("Numeros mayores q 2 y menores q 7:", resultado)
#9
print("\n")
print("========EJERCICIO 9=======")
a = np.array([1, 2, 3, 4]) 
b = np.array([5, 6, 7, 8])
c = np.concatenate((a, b), axis=0)
print(c)
#10
print("\n")
print("========EJERCICIO 10=======")
matriz = np.random.randint(10, 51, size=(4, 5))
print(matriz[matriz%3  == 0])
#11
print("\n")
print("========EJERCICIO 11=======")
matriz = np.random.randint(1, 20, size=(4, 5))
print("Suma:",matriz.sum())
print("Media:",matriz.mean())
#12
print("\n")
print("========EJERCICIO 12=======")
matriz = np.array([[1, 2, 3], [4, 5, 6]])
print("Matriz original",matriz)
matriz_transpuesta = matriz.reshape(1,6)
print("Matriz transpuerta",matriz_transpuesta)

#13
print("\n")
print("========EJERCICIO 13=======")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

producto_matricial = np.matmul(A,B)
print("Matriz A:\n", A)
print("Matriz B:\n", B)
print("Producto Matricial :\n", producto_matricial)