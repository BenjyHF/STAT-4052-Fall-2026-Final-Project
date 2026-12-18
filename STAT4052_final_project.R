# STAT 4052 Final Project (Fall 2026)
# Predicting R package check time from package characteristics
# Data: check_times, from the modeldata package
#
# Sections:
#   0. Data cleaning and train/test split (shared by all three methods)
#   1. Linear regression on the log scale
#   2. Random forest
#   3. Generalized additive model (GAM)
#
# Run top to bottom. The seed and split are set once in Section 0, and
# every method uses the same train_data and test_data.

# =====================================================================
# 0. Data cleaning and train/test split
# =====================================================================
set.seed(4052)

library(mgcv)
library(randomForest)
library(modeldata)
library(MASS)
data(check_times)
table(check_times$status)

# Keep only packages whose check finished (status == 1)
checks<-subset(check_times, status==1, select=-c(package,status))
nrow(checks)
train<-sample(1:nrow(checks), floor(.8*nrow(checks)))
train_data<-checks[train, ]
test_data <-checks[-train, ]

# =====================================================================
# 1. Linear regression on the log scale
# =====================================================================

# ---- 1.1 Box-Cox: which transformation of the response? ----
# Lecture 7, handout pages 13-15
mylm <- lm(check_time~authors+imports+suggests+depends+Roxygen+gh+rforge+descr+
             r_count+r_size+ns_import+ns_export+s3_methods+s4_methods+
             doc_count+doc_size+src_count+src_size+data_count+data_size+
             testthat_count+testthat_size, data=train_data)
boxcox(mylm, plotit=TRUE)
boxcox(mylm, plotit=TRUE, lambda=seq(-0.5,0.5,by=0.1))

# ---- 1.2 Model A: log response, predictors as they are ----
# Lecture 6, handout page 12 for summary(lm()); Lecture 7, page 13 for log(Y)
modelA <- lm(log(check_time)~authors+imports+suggests+depends+Roxygen+gh+rforge+descr+
               r_count+r_size+ns_import+ns_export+s3_methods+s4_methods+
               doc_count+doc_size+src_count+src_size+data_count+data_size+
               testthat_count+testthat_size, data=train_data)
summary(modelA)

# Diagnostics. Ideas: Lecture 5, handout pages 6-8.
# OUTSIDE LECTURES: plot() on a fitted lm and cooks.distance() (no code shown)
plot(modelA)
max(cooks.distance(modelA))

# ---- 1.3 Model B: log response and log of the counts and sizes ----
# OUTSIDE LECTURES: adding 1 before the log, since many predictors are 0.
# Roxygen, gh and rforge are 0/1 indicators, so they are not logged.
modelB <- lm(log(check_time)~log(authors+1)+log(imports+1)+log(suggests+1)+
               log(depends+1)+Roxygen+gh+rforge+log(descr+1)+
               log(r_count+1)+log(r_size+1)+log(ns_import+1)+log(ns_export+1)+
               log(s3_methods+1)+log(s4_methods+1)+log(doc_count+1)+log(doc_size+1)+
               log(src_count+1)+log(src_size+1)+log(data_count+1)+log(data_size+1)+
               log(testthat_count+1)+log(testthat_size+1), data=train_data)
summary(modelB)
plot(modelB)
max(cooks.distance(modelB))

# ---- 1.4 Backward stepwise selection on Model B ----
# Lecture 8, handout page 17 (lecture shows "forward", and says backward is similar)
selected<-step(modelB, direction = c("backward"))
summary(selected)

# ---- 1.5 Test set performance ----
# OUTSIDE LECTURES: predict(), sqrt() and abs() as code.
# Test MSE: Lecture 2, handout page 6. exp() back to seconds: Lecture 7, page 13.
pred_log <- predict(selected, test_data)
pred_sec <- exp(pred_log)

mean((log(test_data$check_time)-pred_log)^2)         # test MSE, log scale
sqrt(mean((test_data$check_time-pred_sec)^2))        # test RMSE, seconds
mean(abs(test_data$check_time-pred_sec))             # test MAE, seconds

plot(pred_sec, test_data$check_time)

# Average actual and predicted time, seconds
mean(test_data$check_time)
mean(pred_sec)

# Comparison: Model A
predA_log <- predict(modelA, test_data)
mean((log(test_data$check_time)-predA_log)^2)
sqrt(mean((test_data$check_time-exp(predA_log))^2))
mean(abs(test_data$check_time-exp(predA_log)))

# Comparison: predicting the training mean for every package
mean((log(test_data$check_time)-mean(log(train_data$check_time)))^2)
sqrt(mean((test_data$check_time-mean(train_data$check_time))^2))
mean(abs(test_data$check_time-mean(train_data$check_time)))

# =====================================================================
# 2. Random forest
# =====================================================================
# Reset the random number generator to where it was right after the split,
# so the forest is the same as when this section is run on its own.
set.seed(4052)
train<-sample(1:nrow(checks), floor(.8*nrow(checks)))

forest<-randomForest(check_time~., data=train_data, mtry=7, ntree=500, importance=TRUE)

print(forest)

round(importance(forest),3)
varImpPlot(forest, type=1, n.var=10, main="Top 10 Predictors of R Package Installation and Testing Time")

pred_time<-predict(forest, test_data)
forest_mse<-mean((pred_time-test_data$check_time)^2)
print(forest_mse)
forest_rmse<-sqrt(forest_mse)
print(forest_rmse)

# =====================================================================
# 3. Generalized additive model (GAM)
# =====================================================================

# Log-transform the predictors except for the three binary indicators
gam_train <- train_data
gam_test <- test_data
vars <- setdiff(names(checks), c("check_time", "Roxygen", "gh", "rforge"))
gam_train[vars] <- lapply(gam_train[vars], log1p)
gam_test[vars] <- lapply(gam_test[vars], log1p)

gam_formula <- check_time ~ s(r_size, bs = "cr", k = 10) +
  authors + imports + suggests + depends + Roxygen + gh + rforge +
  descr + r_count + ns_import + ns_export + s3_methods + s4_methods +
  doc_count + doc_size + src_count + src_size + data_count + data_size +
  testthat_count + testthat_size

log_formula <- update(gam_formula, log(check_time) ~ .)

# ---- 3.1 10-fold cross-validation ----
set.seed(4052)
n <- nrow(gam_train)
folds <- sample(rep(1:10, length.out = n))
pred <- matrix(NA, n, 3)
colnames(pred) <- c("Linear", "GAM_seconds", "GAM_log")

for (i in 1:10) {
  fit_data <- gam_train[folds != i, ]
  valid <- gam_train[folds == i, ]

  linear <- lm(check_time ~ ., data = fit_data)
  gam1 <- mgcv::gam(gam_formula, data = fit_data, method = "REML")
  gam2 <- mgcv::gam(log_formula, data = fit_data, method = "REML")

  pred[folds == i, 1] <- predict(linear, valid)
  pred[folds == i, 2] <- predict(gam1, valid)

  # Convert log predictions to seconds using Duan's smearing estimate
  # Duan (1983), https://doi.org/10.1080/01621459.1983.10478017
  smear <- mean(exp(residuals(gam2, type = "response")))
  pred[folds == i, 3] <- exp(predict(gam2, valid)) * smear
}

errors <- pred - gam_train$check_time
cv <- data.frame(RMSE = sqrt(colMeans(errors^2)), MAE = colMeans(abs(errors)))
round(cv, 4)

# ---- 3.2 Final GAM ----
# The GAM fitted in seconds had the lower cross-validation RMSE of the two GAMs.
gam_final <- mgcv::gam(gam_formula, data = gam_train, method = "REML")
summary(gam_final)$s.table
summary(gam_final)$dev.expl

plot(gam_final, select = 1, se = 1.96, col = "steelblue", lwd = 2,
     xlab = "log(1 + R file size)", ylab = "Partial effect (seconds)")

# ---- 3.3 Test MSE, RMSE and MAE ----
gam_pred <- predict(gam_final, gam_test)
gam_error <- gam_pred - gam_test$check_time

gam_mse <- mean(gam_error^2)
gam_rmse <- sqrt(gam_mse)
gam_mae <- mean(abs(gam_error))

c(MSE = gam_mse, RMSE = gam_rmse, MAE = gam_mae)
sum(gam_pred < 0)
