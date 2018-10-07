# Day 1: Introduction to Generative Model: Classical Generative Model 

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
2. Discriminatory Approach is focused on learning Decision Boundary
3. Generative Approach models the generation process of X by P(X | Y; Ф) and P(Y; θ) and trains θ, Ф
4. Generative Approach models the Class Y ~ P(Y) and Data Generation Process P(X|Y)
5. Generative Approach uses Bayes Rule to predict Class Y: P(Y|X) = P(X|Y)*P(Y) / P(X)
6. If in Generative Approach, the assumption of Probabilistic Models are not matching with real distributions, then the performance of the model may not be good.
7. If in Generative Approach, the assumption of Probabilistic Models are correct, the model is resistant to outliers and can predict well even with little data
8. As number of data increases, the performance of Generative Model reaches the performance of Discriminatory Model

***
Example: Naive Bayes - Spam Filtering
1. Emails are made of Text inputs
2. Feature vector 'x' is a one-hot vector, where x=1 when the i-th word in Dictionary is included in the e-mail
3. Naive Bayes assumes each element x<sub>i</sub> is independent

### Naive Bayes Applications
1. Text Classification / Spam Filtering / Sentiment Analysis
2. Recommendation System
3. Credit Scoring
4. Medical
5. Real-time Prediction
6. Multi-class Prediction

***
### Gaussian Discriminant Analysis
- Naive Bayes only works for Discrete **x**
- GDA works for Continuous **x**
1. In GDA, we assume that P(X|Y) is of Gaussian Distribution
2. y ~ Bernoulli(Ф)
3. x|y = 0 ~ N(μ<sub>0</sub>, Σ)
4. x|y = 1 ~ N(μ<sub>1</sub>, Σ)

#### Given new input x': use Bayes Rule (Maximum A Posterior) to classify Class y'
- argmax[ p(y|x) ] = argmax[ p(x|y) p(y) ]


### Generative Model Pipeline
1. Model _p(y)_ and _p(x|y)_
2. Learn model parameters by maximizing Joint Likelihood _p(x,y) = p(x|y) p(y)_
3. express _p(y|x) = [ p(x|y) p(y) ] / p(x)_
4. predict _argmax [ p(y|x) ] = argmax [ p(x|y) p(y) / p(x) ] = argmax [ p(x|y) p(y) ]_

***
#### Logistic Regression vs. GDA
1. Both are trying to predict the class Y based on data X
2. in Logistic Regression, θ<sup>T</sup>x is a linear function, as x is discrete
3. in GDA, θ<sup>T</sup>x is more complex, in order to deal with continuous x


***
#### Gausian Mixture Model (GMM)
- Multiple Gaussian Distributions in one model
- GMM is Generalization of GDA

##### GMM vs. GDA
1. in GDA, we know P(X) and P(Y)
2. in GMM, we do not know the class label - unsupervised learning