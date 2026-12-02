

\# Lakeshore Ticket Sorter – Evaluation Report



\*\*Prepared for:\*\* Lakeshore Bike Share Support Lead  

\*\*Author:\*\* Vedant Sharma  

\*\*Course:\*\* AIGC 5005 – Lab 09



\## Findings and recommendation



The experiment investigated whether fine-tuning DistilBERT

improves customer support ticket routing compared with

traditional machine learning. Four approaches were evaluated

using identical stratified training samples of 50, 100 and

300 examples across three experimental seeds.



At 300 training examples and seed 22, full DistilBERT achieved

92.08% validation accuracy, compared with 86.67% for TF-IDF,

75.83% for head-only fine-tuning and 29.17% for the majority

baseline. On the 240-message held-out synthetic test set,

DistilBERT achieved 85.83% accuracy and 85.35% macro F1,

compared with TF-IDF's 85.00% accuracy and 84.86% macro F1.

The improvement was modest, representing only two additional

correct predictions.



The learning curve showed that TF-IDF was more effective

with 50 training examples, achieving 65.14% mean validation

accuracy against DistilBERT's 53.61%. Full fine-tuning

overtook TF-IDF at 100 examples and reached 91.25% mean

validation accuracy at 300 examples. This suggests that

full fine-tuning benefits from additional labeled examples.



Two explanations emerged from inspecting saved prediction

errors. First, vague messages such as "I need help with my

last ride" lacked sufficient information for reliable

classification. Second, overlapping terminology and

multiple issues caused confusion between categories.

For example, membership changes were incorrectly classified

as billing issues, while a docking problem combined with

an application login issue was classified as account.

The confusion matrix confirmed nine station-to-account

misclassifications.



On the 40 external messages, DistilBERT achieved 87.50%

accuracy compared with TF-IDF's 72.50%. However, these

messages were AI-generated rather than independently

student-written. Therefore, this comparison is preliminary

and does not satisfy the assignment's independent-message

requirement.



A further limitation was identified by comparing exact

message text across partitions. Although ticket IDs were

disjoint, 28 validation messages and 25 test messages

matched selected training texts. This overlap may inflate

generalization estimates. The original generator and

prescribed split were preserved.



I recommend DistilBERT for a limited human-supervised

routing pilot, rather than immediate autonomous deployment.

Its stronger validation performance and preliminary external

results justify further investigation, but the small

synthetic test improvement may not justify its additional

computational cost. I would reconsider this recommendation

if independently authored or real customer messages fail

to demonstrate a meaningful advantage over TF-IDF.

Additional labeled examples, probability calibration and

evaluation on text-disjoint real-world data are necessary

before production deployment.



