

\---

title: Lakeshore Ticket Sorter

emoji: 🚲

colorFrom: blue

colorTo: green

sdk: gradio

sdk\_version: 6.32.0

app\_file: app.py

pinned: false

\---



\# Lakeshore Ticket Sorter



An AI-powered customer support ticket classification application

developed for Humber College AIGC 5005 - Lab 09.



The application uses a fine-tuned DistilBERT model to classify

English bike-share support messages into four queues:



\- Account

\- Bike fault

\- Billing

\- Station



\## Published model



https://huggingface.co/vedantaxe/lakeshore-ticket-sorter



\## Model performance



\- Validation accuracy: 92.08%

\- Held-out test accuracy: 85.83%

\- Held-out test macro F1: 85.35%



\## Limitations



The model was trained on synthetic support tickets.

Predictions may be incorrect for ambiguous or unfamiliar messages.

Human review is recommended.



This application is an educational prototype.



