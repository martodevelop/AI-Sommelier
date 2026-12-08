# AI-Sommelier-Prevedere la qualità del vino
In questo notebook utilizzeremo un dataset sul vino proveniente da Kaggle per prevedere i punteggi di qualità assegnati dai sommelier (esseri umani).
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