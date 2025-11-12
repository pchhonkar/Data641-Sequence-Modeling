| Model   | Activation   | Optimizer   |   Seq Length | Clip   |   Accuracy |     F1 |   Epoch Time (s) |
|:--------|:-------------|:------------|-------------:|:-------|-----------:|-------:|-----------------:|
| LSTM    | tanh         | adam        |           50 | No     |     0.7902 | 0.7897 |             12.3 |
| LSTM    | tanh         | sgd         |           50 | No     |     0.5029 | 0.3465 |              8.9 |
| LSTM    | tanh         | rmsprop     |           50 | No     |     0.8088 | 0.8088 |             13.7 |
| LSTM    | tanh         | adam        |           25 | No     |     0.7411 | 0.7395 |             10.9 |
| LSTM    | tanh         | adam        |          100 | No     |     0.8359 | 0.8359 |             16.3 |
| LSTM    | tanh         | adam        |           50 | Yes    |     0.7939 | 0.7939 |             13.1 |
| RNN     | tanh         | adam        |           50 | No     |     0.7454 | 0.742  |           1449.9 |
| BiLSTM  | tanh         | adam        |           50 | No     |     0.7808 | 0.7785 |             88.4 |
| LSTM    | sigmoid      | adam        |           50 | No     |     0.8044 | 0.8044 |           2176.6 |
| LSTM    | relu         | adam        |           50 | No     |     0.6042 | 0.5516 |           2006.5 |