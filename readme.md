# Machine Learning From Scratch: A Mathematical Journey

> "What I cannot create, I do not understand." - Richard Feynman

Welcome to my comprehensive exploration of machine learning algorithms! This repository represents my commitment to understanding the mathematical foundations that power modern artificial intelligence, built one algorithm at a time from the ground up.

## Why This Journey Matters

Machine learning can seem like magic when you use high-level libraries like scikit-learn or TensorFlow. You call a function, pass in your data, and somehow the computer learns to recognize patterns, make predictions, or discover hidden structures. But this apparent simplicity masks profound mathematical beauty and computational elegance that deserves to be understood deeply.

I embarked on this journey because I believe that truly mastering machine learning requires more than knowing which function to call. It demands understanding why algorithms work, when they fail, and how mathematical principles translate into practical solutions. By implementing every algorithm from scratch, I am building the intuition that separates practitioners who can adapt and innovate from those who can only apply existing tools.

## The Philosophy Behind This Project

This repository embodies a learning philosophy centered on building understanding from first principles. Rather than rushing to use sophisticated libraries, I am deliberately taking the longer path of implementing mathematical operations, statistical functions, and learning algorithms using only basic Python. This approach might seem inefficient initially, but it creates a foundation of knowledge that makes advanced topics accessible and debugging intuitive.

Think of this project as constructing a skyscraper of knowledge. The mathematical primitives I implement first form the foundation, supporting the algorithms that will eventually become complete machine learning solutions. Each function I write, each concept I document, and each visualization I create strengthens this foundation and makes the next level of complexity manageable.

## Learning Resources and Inspiration

My learning journey draws from carefully selected resources that emphasize both theoretical understanding and practical implementation. The primary guide for this exploration is "Machine Learning in Action" by Peter Harrington, a book that bridges the gap between mathematical theory and working code. Harrington's approach of implementing the "Top 10 Algorithms in Data Mining" provides a structured curriculum that covers the most important machine learning concepts without getting lost in academic abstraction.

Complementing this foundation are the excellent video lectures from CampusX, which you can find at their YouTube channel (https://www.youtube.com/@campusx-official). These lectures provide visual intuition and alternative explanations that help cement the mathematical concepts I encounter in the book. The combination of reading, watching, and implementing creates multiple pathways for understanding complex ideas.

## Repository Structure and Learning Path

This repository is organized to reflect the natural progression of machine learning knowledge, starting with fundamental mathematical operations and building toward sophisticated algorithms. The structure follows a carefully planned learning sequence that ensures each new concept builds upon previously mastered material.

The foundations folder contains implementations of basic mathematical operations that form the building blocks of machine learning algorithms. Here you will find functions for matrix operations, statistical calculations, and probability computations, all implemented without relying on external mathematical libraries. These primitives might seem elementary, but they are essential for understanding how machine learning algorithms actually compute their results.

As the repository grows, you will find implementations of classification algorithms that learn to categorize data, regression methods that predict continuous values, clustering techniques that discover hidden patterns, and ensemble methods that combine multiple algorithms for improved performance. Each algorithm comes with comprehensive documentation explaining not just how it works, but why it works and when you should choose it over alternatives.

## The Vision: Building a Personal Machine Learning Library

While learning remains the primary goal, I envision this project eventually evolving into a personal machine learning library that I can use for real projects. This library will be uniquely valuable because I will understand every line of code it contains. Unlike black-box libraries where mysterious functions produce inexplicable results, my personal library will be completely transparent and customizable.

This transparency becomes invaluable when debugging fails, when standard algorithms need modification for specific problems, or when you need to explain how your model reaches its conclusions. Having implemented every algorithm myself, I will be able to trace through the exact computational steps, identify where problems occur, and modify the underlying logic when necessary.

## Documentation Philosophy

Each implementation in this repository includes extensive documentation designed to teach rather than simply describe. The README files explain not just what each algorithm does, but why someone invented it, what mathematical insights make it work, and how it fits into the broader landscape of machine learning approaches.

I write these explanations as if teaching someone encountering these concepts for the first time. This approach forces me to clarify my own understanding while creating a resource that others can use to accelerate their learning. Mathematical formulas are accompanied by intuitive explanations, code is commented extensively to explain the reasoning behind each step, and visualizations illustrate how algorithms behave on different types of data.

## Contributing to the Community

This repository is freely available for anyone who wants to understand machine learning algorithms more deeply. If you are struggling with a particular concept, you might find my step-by-step implementations and explanations helpful. If you discover errors in my code or explanations, I welcome corrections and suggestions. Learning is most effective when it becomes a collaborative process where different perspectives illuminate different aspects of complex topics.

The machine learning community has been generous in sharing knowledge through open-source libraries, research papers, and educational content. This repository represents my contribution to that tradition of sharing, offering a detailed record of one person's journey from mathematical foundations to working machine learning systems.

## Getting Started

If you are new to machine learning or want to deepen your understanding of familiar algorithms, I recommend starting with the foundations folder and working through the implementations in order. Each algorithm builds upon concepts introduced in earlier implementations, so following the planned sequence will provide the smoothest learning experience.

For each algorithm, read the theoretical explanation first, then study the implementation, and finally experiment with the code on different datasets. This cycle of reading, implementing, and experimenting will help you develop the deep understanding that transforms machine learning from mysterious magic into comprehensible mathematics.

## A Personal Note on Learning

This journey represents more than just acquiring technical skills. It embodies a commitment to understanding rather than mere application, to building knowledge that will remain valuable as technologies evolve, and to developing the mathematical intuition that enables innovation rather than just implementation.

Machine learning is fundamentally about recognizing patterns, making predictions, and discovering structure in data. These are profoundly human activities that we are teaching computers to perform through mathematical algorithms. By understanding these algorithms deeply, we gain insight not just into how computers can learn, but into the nature of learning itself.

Welcome to this exploration of machine learning from first principles. Whether you are beginning your own journey or seeking to deepen existing knowledge, I hope you find these implementations and explanations valuable companions along the way.

---

_This repository is actively maintained as I progress through my machine learning studies. Check back regularly for new implementations, improved explanations, and additional resources._

**Current Status**: Building mathematical foundations and implementing basic algorithms
**Next Milestone**: Complete implementation of all classical machine learning algorithms
**Long-term Goal**: Transition to deep learning implementations while maintaining the same first-principles approach

## Development log

### 2026-04-08
- Simplify the training loop so the reported count matches the count actually performed.
- Extract the autograd engine so the message is written once and read by everyone.

### 2026-04-10
- Pin the makemore notebook so a truncated input is rejected rather than silently accepted.

### 2026-04-11
- Extract the micrograd graph so the retry stops at the first success.
- Validate the batch sampler so a failure names the thing that actually failed.

### 2026-04-13
- Land the autograd engine so the ordering holds across runs.

### 2026-05-10
- Extract the batch sampler so a failure names the thing that actually failed.

### 2026-05-11
- Simplify the tokenizer so the slow path is only taken when it is needed.
- Guard the batch sampler so the message is written once and read by everyone.

### 2026-05-12
- Unify the tokenizer so the two paths can no longer disagree.
- Audit the makemore notebook so the same input no longer produces two different results.

### 2026-05-14
- Hoist the autograd engine so a failure names the thing that actually failed.
- Rework the batch sampler so a truncated input is rejected rather than silently accepted.
- Tighten the perplexity check so a failure names the thing that actually failed.

### 2026-06-24
- Rewrite the tokenizer so the reported count matches the count actually performed.

### 2026-06-25
- Extract the makemore notebook so the error survives the round trip instead of being flattened.

### 2026-06-26
- Trace the tokenizer so a stale cache cannot outlive its source.

### 2026-06-27
- Extend the perplexity check so the slow path is only taken when it is needed.

### 2026-07-15
- Land the perplexity check so the two paths can no longer disagree.
- Validate the autograd engine so the reported count matches the count actually performed.

### 2026-09-11
- Land the batch sampler so the message is written once and read by everyone.
- Fix the makemore notebook so the reported count matches the count actually performed.
