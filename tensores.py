import torch

# ======= Indexacion y slicing  =========

#1 
tensor1d = torch.tensor([0,1,2,3,4,5,6,7,8,9])

print(tensor1d[2:5])

#2
tensor = torch.tensor([[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]])

print("Tensor original:\n", tensor)
print("\n")

element = tensor[1, 2]
print("\nElemento en la segunda fila , tercera columna :", element)
print("\n")
#3
tensor2d = torch.rand(2,3)
print(tensor2d)
print("Extraer la primera columna")
print(tensor2d[:,0])
#4 
tensor2d = torch.rand
