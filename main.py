
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical



df = pd.read_csv("winequality-red.csv", delimiter=';')
print(df.head())

# Per garantire che il nostro output sia valido, dobbiamo assicurarci che i dati in ingresso siano di buona qualità. 
# Ciò implica l'esecuzione di alcune fasi di pre-elaborazione, necessarie per trasformare i dati nel formato corretto e verificare che siano statisticamente bilanciati.
#Prepariamo un dataset tabulare per addestrare un modello di classificazione separando le variabili di input dal target, normalizzando i dati e dividendoli in training e test set

#Definiamo le variabili X ed Y - X è il nostro training dataset e Y è il nostro Validation set
X = df.drop(columns=["quality"])  #Rimuoviamo la colonna "Quality" dal DataFrame df
y = df["quality"]   # y contiene la variabile target, cioè la colonna "Quality"

y = to_categorical(y - y.min()) 
#shifta i valori delle classi affinché partano da 0 (ad esempio, se i punteggi di qualità vanno da 3 a 8, sottraendo 3 diventano 0–5). 
#È necessario perché la codifica one-hot in Keras/TensorFlow si aspetta indici interi a partire da 0
#Converte ogni etichetta intera in un vettore one-hot. Esempio: se ci sono 6 classi (0–5), la classe 2 diventa [0, 0, 1, 0, 0, 0]


scaler = StandardScaler()    #(scikit-learn) Trasforma ogni colonna di X in modo che abbia media 0 e deviazione standard 1: $z = \frac{x - \mu}{\sigma}$
X_scaled = scaler.fit_transform(X)   #calcola media ($\mu$) e deviazione standard ($\sigma$) su X e applica subito la trasformazione. Serve a mettere variabili con scale diverse (es. alcol vs. solfati) sullo stesso ordine di grandezza, aiutando la discesa del gradiente e molti algoritmi di ML
     

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42) #Mescoliamo e dividiamo i dati in 80% training (X_train, y_train) e 20% test (X_test, y_test), grazie a test_size=0.2
#Random_state=42Fissiamo il seed casuale così la divisione è riproducibile a ogni esecuzione.

#Costruiamo l'architettura del modello- 3 Livelli. Necessario definire che tipo di modello utilizziamo (ne esistono centinaia). La Funzione Sequential ,da tensorflow.keras , crea una rete neurale i cui livelli sono 
#sovrapposti l'uno all'altro

model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation="relu"), #Primo layer nascosto
    Dense(32, activation="relu"),                              #Secondo layer nascosto
    Dense(y_train.shape[1], activation="softmax")              #Output layer in multi-class classifications -deve essere uguale al numero di categorie di classificazione nel set di dati: 2
])
#Il modello utilizza la funzione di attivazione softmax

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]) 

#Questa riga addestra la rete neurale utilizzando i dati di addestramento e registra l'avanzamento dell'apprendimento.

history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2, verbose=1)


#Testiamo il modello addestrato su nuovi dati per verificare con quale efficacia funzioni.

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy:.2f}")



#Grafico
plt.plot(history.history['accuracy'], label='Train Accuracy', linestyle='solid', color='black')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linestyle='dashed', color='black')

plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()


#Salvataggio del modello su disco
model.save('wine_model.keras')



