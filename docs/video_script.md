# DeepCSAT – Video Presentation Script (target 17–19 min)

Screen layout: notebook in Colab or Jupyter, plus a terminal with the API and a browser tab with Streamlit. Times are approximate. Speak naturally; you don't need to read this word for word.

---

## 1. Introduction (1.5 min) – *show notebook title + README*

"Hi, I'm Anson. This is my DeepCSAT capstone. I built a **deep learning model, an artificial neural network**, that predicts the **customer satisfaction score, from 1 to 5**, for customer-support interactions on an e-commerce platform called Shopzilla.

The input is everything we know about a support ticket: the channel, the issue category, the timestamps, the product and order details, the agent who handled it, and the customer's free-text remark. The output is a probability for each CSAT score, an expected score, and a **dissatisfaction risk**, which is the probability that the customer gives a 1 or a 2.

Tech stack: **Python, pandas and scikit-learn** for data work, **TensorFlow/Keras** for the ANN, **KerasTuner** for hyper-parameter search, and for local deployment a **FastAPI** REST service plus a **Streamlit** dashboard."

## 2. Problem Understanding (2 min) – *show Problem Statement cell*

"Why predict CSAT at all? In e-commerce, satisfaction drives repeat purchases, retention and word of mouth. An unhappy customer after a bad support call is very likely to churn and to tell other people.

Today companies rely on **surveys**. Surveys are slow, they come back after the damage is done, and most customers never answer them, so the score only reflects the people who bother to respond.

A predictive model scores **every** ticket the moment the agent responds. That lets the support team:
- call back likely detractors right away, before they churn,
- monitor satisfaction per agent, team, channel and category in real time,
- and measure which levers actually move satisfaction, like response speed or routing.

So the business value is **real-time decision making**, not just a report at the end of the month."

## 3. Data Understanding & Preparation (2 min) – *scroll sections 1–3, charts 1, 4, 5*

"The dataset has about **86 thousand interactions from August 2023, with 20 columns**. There are no duplicates. Some columns are mostly empty: handling time is 99.7% missing, so I dropped it, and the order fields like city, product and price are about 80% missing. They go missing *together*, which tells me it's a type of ticket, one with no catalogue order, so I kept that as information with 'Unknown' levels and presence flags instead of imputing fake values.

The target is very imbalanced: **69% of customers give a 5, and 13% give a 1**. The scores are polarised.

Feature engineering:
- **Time:** I parsed every timestamp and built **response time** in minutes. 3.6% of rows had negative response times, which are clock errors, so I flagged them instead of dropping them. I also built a cyclical hour of day, weekday, order age and survey lag.
- **Skewed numerics** like price and response time got a log transform.
- **Text:** I cleaned the remarks: lower-casing, contraction expansion, removing URLs, digits and punctuation. I deliberately **kept stop-words like 'not'**, because 'not resolved' means the opposite of 'resolved'.
- **Categoricals:** one-hot for low cardinality, and **entity embeddings** for agents and cities, because there are about 1,400 agents and 1,800 cities.

The EDA already shows the main story. Chart 4: the detractor rate goes from **9% when we respond within 5 minutes to 36% when the customer waits more than a day**. Chart 5: customers who write a remark, especially a long one, are much more likely to be unhappy.

I also ran three hypothesis tests. Detractors wait longer (Mann-Whitney), CSAT depends on channel (chi-square), and trainee agents have a higher detractor rate (two-proportion z-test). All three are significant."

## 4. ANN Architecture & Training (2.5 min) – *section 7, Model 3 explanation cell + architecture table*

"Why an ANN? The data mixes categorical, numeric and free text, and the charts show satisfaction comes from **interactions**: a slow response *on an expensive item* with an angry remark. A neural network can learn those non-linear interactions, and it can take all three input types in one model.

I built three models, step by step:
1. **Baseline MLP:** everything one-hot plus numeric, into three dense layers. It can't read the text.
2. **Entity-embedding ANN:** agents, cities, supervisors and sub-categories become learned dense vectors. Same quality with **4 times fewer parameters**.
3. **DeepCSAT**, the final model: the embedding model plus a **text branch**. Words go through an embedding, then average pooling for overall tone and a 1-D convolution with max pooling to catch phrases like 'not picked up'.

The trunk is Dense → BatchNorm → ReLU → Dropout, 256 → 128 → 64 units, with a **5-way softmax** output. An important design choice: all preprocessing (lookups, text vectorisation, normalisation) is **inside the Keras model**, so deployment is just one file.

Training: a stratified **70/15/15 split**, tf.data batches of 512, Adam, **early stopping** with best-weight restore, ReduceLROnPlateau, and **softened class weights** against the imbalance. I tuned with **KerasTuner random search** over depth, width, dropout, L2, learning rate and the text-branch sizes, then ran **5-fold stratified cross-validation**."

## 5. Evaluation & Prediction Quality (2 min) – *comparison table, final evaluation figure, error analysis*

"Accuracy is misleading here: always predicting 5 already gives 69%. So I focused on:
- **Quadratic weighted kappa**, which suits an ordinal score and punishes big misses more,
- **Detractor ROC-AUC**, how well the model ranks unhappy customers above happy ones.

Results on the untouched test set: logistic regression and the structured-only networks reach QWK of about **0.31** and AUC of about **0.76**. Adding the text branch jumps to **QWK 0.41 and AUC 0.81**, and cross-validation gives **0.41 ± 0.01**, so it is stable.

The 'at-risk' flag, with its threshold tuned on validation data, catches **about half of all detractors with about 50% precision**, while flagging 14% of tickets. Random flagging would be right only 14.6% of the time.

Error patterns, to be honest about the limitations: the hard label only ever predicts 1 or 5, because the data is so polarised that even 4s look like 5s. So in practice we use the **probabilities**, the expected score and the risk. Also, on tickets with a remark the AUC is **0.92**, while on silent tickets it is 0.70. Text matters a lot."

## 6. Business Insights & Local Deployment (2 min) – *insights cells → terminal → Streamlit*

"Insights:
- Permutation importance: **remark text first, then response time**, then order value and issue category.
- **What-if simulation:** if every slow ticket had been answered within 5 minutes, predicted dissatisfaction risk for those tickets drops by **30%**. That's the cheapest lever.
- Risky segments: Email, cancellations, order issues, high-value mobile and appliance orders, trainee agents, and the morning shift.
- Interesting point: **agent identity adds almost nothing** once the ticket content is known, so raw agent rankings mostly reflect ticket mix. I compare agents on actual-versus-expected instead.

**Deployment demo:**
*(terminal)* `make api` starts the FastAPI service. In Swagger at /docs I send an angry email ticket with a 30-hour delay → predicted CSAT 1, risk 99%, at_risk true.
*(browser)* `make app`, the Streamlit dashboard. I score a single ticket: change the wait time and the remark and watch the risk move. Then the batch tab: upload a CSV, see the mean expected CSAT, the at-risk share, risk by category or supervisor, and download the scored file. The model card tab shows the metrics and feature importance.

For ongoing use, the support CRM would call `/predict` when a ticket is responded to, and the risky tickets go into a call-back queue."

## 7. Challenges, Optimization & Improvements (1.5 min)

"Challenges:
- **Feature complexity:** messy timestamps, negative durations, and 80% structurally missing fields. I solved these with flags instead of dropping data.
- **Categorical encoding:** thousands of agents and cities. Entity embeddings plus an out-of-vocabulary bucket for rare levels.
- **Overfitting:** the models converge in about 10 epochs, so I relied on dropout, L2, BatchNorm, early stopping and validation-only tuning.
- **Imbalance:** I tested class-weight strengths. Full balancing collapsed accuracy to 42%, and the square-root weighting was the best compromise.
- **Deployment:** Keras 3 needs tf.data for string inputs, and an empty remark broke masked pooling with NaNs, so I removed the masking. Putting preprocessing inside the model removed train/serve skew.

Future improvements: pretrained multilingual sentence embeddings (the remarks mix English and Hindi), an ordinal loss like CORAL, a real-time dashboard on the live ticket stream, and drift monitoring."

## 8. Learnings & Practical Value (1.5 min)

"What I learned:
- Most of the gain came from **data understanding and the right inputs**, especially the text, not from hyper-parameter tuning. Tuning moved the numbers a little, while adding text moved QWK by 0.1.
- For a business problem you have to choose **metrics that match the decision**: QWK and detractor AUC here, not accuracy.
- Building preprocessing into the model makes deployment much safer.

The most important customer-service insight: **speed and listening**. Respond fast, and read what the customer writes.

The value of predicting satisfaction proactively is that you can fix the experience *before* the customer leaves, for every ticket and not just surveyed ones. This could be extended to live chat streaming, agent coaching dashboards, and linking predictions to churn and revenue. Thank you."

---

## Follow-up interview questions – prepared answers

**Why did you choose an ANN?** The inputs are mixed (categorical, numeric, text) and satisfaction depends on interactions between them. An ANN handles all three in one end-to-end model, learns embeddings for high-cardinality fields and words, and gives calibrated probabilities through softmax. I benchmarked it against logistic regression: the ANN with the text branch gains about 0.1 QWK and 0.06 AUC.

**Which features were most useful?** Customer remark text, by a wide margin. Then response time, order/product value and issue sub-category. Agent, city and calendar features added little once those were known.

**How would you reduce overfitting?** I already use dropout, L2, BatchNorm, early stopping, an OOV bucket for rare categories, and tuning on validation only, with 5-fold CV confirming stability (std 0.013). Further options: label smoothing, fewer or smaller embeddings, data augmentation for the text, and averaging fold models as an ensemble (+0.015 QWK).

**How would you improve it for real-time prediction?** It is already fast (milliseconds per ticket). For production I'd put the FastAPI service in Docker behind the CRM webhook, stream tickets through Kafka, score live chat text as it arrives, log predictions for drift monitoring, and retrain monthly with `make train`.

**How would businesses use the predictions?** An at-risk queue for supervisor call-backs, SLA alerts on aging tickets, a real-time CSAT dashboard per team and category, fair agent coaching (actual vs expected detractor rate), and root-cause analysis from the high-risk words and categories.
