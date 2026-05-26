# Motivation -

How the geometry of the norm we choose shapes the solution we get out.

Algorithm: PDHG — Primal-Dual Hybrid Gradient. Same code, same iteration — only the parameter p changes.

# What are we solving?
The problem is this: I have an observed signal v — a 2D function defined on a grid — and I want to find a clean reconstruction u. Two things must hold. First, u should be close to v — that's the data fidelity term. Second, u should be smooth — that's the regularization term. We balance them like this:


<img width="1792" height="195" alt="image" src="https://github.com/user-attachments/assets/f9b80d08-2836-4096-8712-a9635d42c789" />


p controls the geometry of both terms simultaneously — that is the key design choice.

# Fidelity vs Regularization
The data fidelity term is the evidence: don't stray too far from what you measured. The regularization term is the prior: prefer solutions that are smooth. The balance between them is τ_reg — a hyperparameter.

### Note:- this regularizer penalises the gradient of u — not the magnitude of u itself. That means it penalises roughness, not size. That's a fundamentally different prior from ridge regression.

# Why not gradient descent?
why we need PDHG at all. The problem has two properties that rule out simpler methods.

## Non-smoothness
When p is close to 1, the objective is not differentiable everywhere. There's a kink at zero. Gradient descent simply cannot work — there's no gradient to follow at that point. Standard subgradient methods exist but have poor convergence rates.

## Composite structure
The regularization term is composed with a linear operator — the gradient operator L = ∇. This couples all pixels together through the gradient. You cannot split the problem cleanly into independent subproblems.

## PDHG splits into three cheap steps per iteration — no matrix inversions, no smoothness assumptions:

<img width="1824" height="416" alt="image" src="https://github.com/user-attachments/assets/efc90e42-dec0-4da7-9c61-1f626f96d7a3" />


### IMPORTANT:- the same algorithm works for every p greater than or equal to one.

# Question - How does this compare to ADMM? 
ADMM is conceptually similar but requires solving a linear system at each step — it involves the inverse of L-transpose-L plus identity. PDHG avoids this, using only cheap forward and backward passes through L. For large images, this matters a lot.

# What the proximal operators actually compute?
Both proximal operators in our problem have closed-form solutions — there's no inner loop, no iteration inside the iteration. Each step is cheap and exact.

### Proximal of f — data term

prox(u)  =  (u + τ^(1/(p−1)) · v)  /  (1 + τ^(1/(p−1)))    then  × Z
<img width="1041" height="56" alt="image" src="https://github.com/user-attachments/assets/9d585905-0be2-4211-b878-9df7da985516" />


Pulls u toward v, weighted by step size τ. The Z multiplication hard-zeros anything outside domain [−1,1]². This is the boundary condition.

### Proximal of g* — dual / regularization term
prox(ζ)  =  ζ  /  (1 + 1 / (τ_reg · σ^(1−p)))
<img width="700" height="56" alt="image" src="https://github.com/user-attachments/assets/2e7f2fc5-1c7f-4459-9fb8-f2731d75b7dd" />


A simple pointwise scaling on the gradient field ζ. Acts on every pixel independently — embarrassingly parallel, scales to any image size.

# What changes as p varies?
## p = 1  (Total Variation)- 
The proximal becomes soft-thresholding. The regularizer promotes piecewise constant solutions — sharp edges, exactly flat regions. This is the standard in compressed sensing MRI. It's what allows undersampling k-space by a factor of 4 or more without losing diagnostic quality

## p = 2  (Tikhonov / H¹)- 
Classical Tikhonov regularization. The solution is maximally smooth — a soft dome shape. This is matched to Gaussian noise by maximum likelihood theory. If your noise model is Gaussian, p equals 2 is theoretically optimal for the data term.

## p = 5 to 7-
Transitional regime. The solver strongly avoids any steep gradient — it would rather distribute the 'slope budget' as evenly as possible across the image. More rounded than p equals 2, but not yet maximally uniform. This is active research territory — somewhere between TV edges and full Tikhonov smoothness.

## p → ∞  (infinity norm)-
Approaches the infinity norm. The regularizer penalises the single worst gradient in the image — so the solution becomes maximally uniform, with no region steeper than any other. In practice at p equals 7.3 you can already see this: the tent function becomes a smooth, rounded dome. Used in radiotherapy for dose map smoothing where uniformity is critical.

# The bridge to deep learning:
Networks like MoDL, VarNet, and E2E-VarNet — which are used in clinical FastMRI today — are essentially PDHG unrolled into a neural network:

•	Each PDHG iteration becomes a network layer
•	The proximal operator is replaced by a learned CNN denoiser
•	τ_reg becomes a learnable parameter
•	The gradient operator ∇ becomes a learnable convolutional filter

So this work is not separate from deep learning — it is the mathematical foundation that modern learned reconstruction methods are built on. Understanding PDHG means understanding what those networks are doing at every layer.



## Question- Why not just use a neural network?
PDHG gives convergence guarantees, interpretability, and requires zero training data. Neural networks are black boxes — you cannot prove they converged or explain what the solution means mathematically. More importantly: PDHG is what those networks are doing internally. VarNet and MoDL are unrolled PDHG. Understanding the classical method means understanding the modern one.

## Question - How is this different from L2 regularization in ridge regression?
Ridge regression penalises the magnitude of u itself — its size. This problem penalises the gradient of u — its roughness. The prior is completely different. Ridge says 'don't be large'. This says 'don't be rough'. For image reconstruction, the gradient prior is the physically meaningful one.

# CONCLUTION - This is a study of how the norm geometry — controlled by p — shapes the solution of a variational regularization problem, solved by PDHG, , which is the algorithmic backbone of modern medical image reconstruction from compressed sensing MRI to CT.













# Master-Thesis-ODL-Implementation
I have implemented a functional, objective is to find the min of functional using newton's solver

Here is the link to the newton's method implementation 
https://github.com/odlgroup/odl/blob/master/src/odl/solvers/smooth/newton.py

here is the link to the Congugate_gradient implementation 
https://github.com/odlgroup/odl/blob/master/src/odl/solvers/iterative/iterative.py

Here is the implemenation of the line search
https://github.com/odlgroup/odl/blob/master/src/odl/solvers/util/steplen.py

Here is a test run of the newton's method as a solver
https://github.com/odlgroup/odl/blob/master/src/odl/test/solvers/smooth/smooth_test.py
