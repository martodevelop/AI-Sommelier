# AI-Sommelier-Prevedere la qualità del vino
Costruiremo, addestreremo e salveremo una rete neurale artificiale (MLP — Multi-Layer Perceptron) con TensorFlow / Keras per classificare la qualità del vino rosso (winequality-red.csv) a partire dalle sue proprietà chimiche (acidità, alcol, solfati, pH, ecc.).
Utilizzeremo un dataset sul vino proveniente da Kaggle per prevedere i punteggi di qualità assegnati dai sommelier (esseri umani).
https://www.kaggle.com/datasets/yasserh/wine-quality-dataset

## Configurazione
Iniziamo importando tutte le librerie che utilizzeremo per completare questo compito:

Pandas: una libreria basata su Python per la manipolazione e l'analisi dei dati, che mette a disposizione strutture dati come i DataFrame, utili per gestire i dati strutturati in modo più efficiente.
NumPy: supporta array multidimensionali di grandi dimensioni e fornisce funzioni matematiche per eseguire operazioni su tali array in modo efficiente.
Sklearn: una libreria di machine learning molto diffusa in Python, che offre strumenti semplici ed efficaci per il pre-elaborazione dei dati, la classificazione, la regressione, il clustering e la valutazione dei modelli; è costruita basandosi su NumPy, SciPy e Matplotlib.
Sklearn/train_test_split: suddivide un dataset in sottoinsiemi di addestramento (training) e test, consentendo una migliore valutazione dei modelli di machine learning.
Sklearn/StandardScaler: standardizza i dati numerici, scalandoli in modo che abbiano una media pari a 0 e una deviazione standard pari a 1.
TensorFlow: un framework di deep learning sviluppato da Google, progettato per costruire e addestrare modelli di machine learning — in particolare reti neurali profonde — con supporto per l'accelerazione tramite GPU e una distribuzione scalabile.
TensorFlow/Sequential e Dense: TensorFlow consente di costruire un modello di machine learning strato dopo strato. 
"Sequential" rappresenta una pila lineare di strati in Keras (l'API di deep learning di TensorFlow), mentre "Dense" indica uno strato in cui ogni neurone è collegato a tutti i neuroni dello strato precedente.
TensorFlow/to_categorical: converte etichette espresse come numeri interi nel formato "one-hot encoded", utile per problemi di classificazione multiclasse nell'ambito del deep learning.

## Data processing
Per garantire la validità dei nostri risultati, dobbiamo assicurarci che i dati in ingresso siano di buona qualità. Ciò richiede alcune fasi di pre-elaborazione, finalizzate a trasformare i dati nel formato corretto e a verificarne il bilanciamento statistico.

Per prima cosa, definiamo le variabili X e Y: X rappresenta il nostro set di addestramento (training set), mentre Y costituisce il nostro set di validazione (validation set). Poiché l'obiettivo è prevedere la qualità, impostiamo la colonna relativa alla "qualità" come variabile Y, destinando tutti gli altri dati alla variabile X.



X = df.drop(columns=["quality"])
y = df["quality"]
     
We one-hot encode the target variable, which means converting the labels into a format where each class has its own column with a 1 in the corresponding class and 0s elsewhere. This is useful for multi-class classification problems where the model needs to learn to distinguish between multiple categories. By subtracting y.min(), we shift the class labels so that they start from 0 (e.g., if the smallest label is 3, then 3 becomes 0, 4 becomes 1, etc.).


y = to_categorical(y - y.min())
     
We then scale the values to have a mean of 0 and standard deviation of 1. Many machine learning algorithms perform better when numerical features are standardized, especially methods that rely on distance and it prevents features with large values from dominating the learning process.


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
     
We then use the prebuilt function train_test_split to split the dataset randomly such that our training set is 80% of the data and the test set is the remaining 20%.


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Creazione e compilazione del modello

Architettura Sequential: impila tre livelli densi (Dense):

    1. 64 neuroni con attivazione relu e input_dim=X_train.shape[1] (pari al numero di variabili chimiche).

    2. 32 neuroni con attivazione relu per estrarre combinazioni non lineari più astratte.

    3. Livello di output con y_train.shape[1] neuroni e attivazione softmax, che restituisce una distribuzione di probabilità su tutte le classi di qualità.

Compilazione (model.compile): usa l'ottimizzatore adam, la funzione di perdita categorical_crossentropy (adatta a etichette one-hot multiclasse) e monitora l'accuracy.
# Build and train the model


Next we build the model. Below we have a three later model. The first layer is made up of 64 neurons, the second layer has 32, and the last layer is a softmax function that assigns probabilities to each possible class. The model outputs a probability distribution over all possible categories.


model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation="relu"),
    Dense(32, activation="relu"),
    Dense(y_train.shape[1], activation="softmax")
])





# Visualise the results
We can now visualize the training process and compare the training and validation results.


import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='Train Accuracy', linestyle='solid', color='black')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linestyle='dashed', color='black')

plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()
