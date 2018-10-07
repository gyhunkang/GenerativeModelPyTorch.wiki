# Day 1: Introduction to Generative Model: Classical Generative Model 

### 1. Re-visit Discriminative Model
 - Linear Regression: why do we use the Mean Squared Error (L2) cost function?
 
 *  The MSE cost function is derived from:
       1.  Gaussian noise
       2.  Maximum Likelihood Estimation of θ (where y = θ * x)

***
- Logistic Regression: why do we use the Cross Entropy cost function?
*  assuming:
1. Data are independent
2. Outcome is of Bernoulli Distribution (Binary 0/1)
3. Maximum Likelihood Estimation of θ using Gradient Ascent

***
Both cost functions are same as Maximizing Log-Likelihood in the Probability sense.

***
***
### Discriminatory vs. Generative Approach
1. Discriminatory Approach models the label Y by P(Y | X ; θ) when given X, and trains θ
2. Generative Approach models the generation process of X by P(X | Y; Ф) and P(Y; θ) and trains θ, Ф
***
Example: Naive Bayes - Spam Filtering
1. Emails are made of Text inputs
2. Feature vector 'x' is a one-hot vector, where x=1 when the i-th word in Dictionary is included in the e-mail
3. Naive Bayes assumes each element x<sub>i</sub> is independent

