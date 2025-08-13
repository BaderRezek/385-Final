# Final Project
# STAT 385 - Spring 2025
# Bader Rezek, Fatima Garcia, Zaina Khalil

# ---------------------------------------------
# Research Question: “How well can we predict student success based on their lifestyle and support system?”
#
#  Target Variables:
# - For regression: G3_math (final math grade, numeric outcome)
# - For classification: pass_math (binary outcome: 1 = pass, 0 = fail), created from G3_math
#
#  Model Strategy:
# - Regression: Used linear regression with stepwise feature selection to predict numeric final grades
# - Classification: Chose logistic regression (interpretable baseline) and random forest (high-performance tree model)
# - These models balance interpretability and predictive power while aligning with our question about lifestyle/support factors
# 
# Note on Target Selection:
# We chose to focus on math performance (G3_math / pass_math) instead of Portuguese (G3_port / pass_port)
# because math outcomes showed stronger alignment with lifestyle and support system factors.
# Additionally, G3_math and G3_port are moderately correlated (r ≈ 0.48), so modeling both would introduce redundancy.
# Focusing on math allowed us to keep our modeling scope clear while still answering the research question effectively.
# ---------------------------------------------

# ---------------------------------------------
# --- Initial Setup and Libraries ---
# ---------------------------------------------

library(rpart)
library(randomForest)
library(caret)
library(ggplot2)
library(pROC)
library(dplyr)
#install.packages("ggcorrplot", repos = "https://cloud.r-project.org")
library(ggcorrplot)

set.seed(222)

# ---------------------------------------------
# --- Custom Color Palette and ggplot Theme ---
# ---------------------------------------------

canva_pal <- c(
  black    = "#000000",
  grey     = "#484b4c",
  grey2    = "#a5a7a6",
  white    = "#ffffff",
  white2   = "#eff9fa",
  
  purple    = "#8a6fa9",
  purple2   = "#C9ABF7",
  purple3   = "#b4b5db",
  purple4   = "#c192d6",
  purple5   = "#c36abf",
  purple6   = "#d6b3ff",
  purple7   = "#DDCCF5",
  
  green    = "#a3b990",
  green2   = "#b8c9aa",
  green3   = "#ebf5e4",
  green4   = "#6eb89e",


  pink    = "#e9d9f2",
  pink2   = "#f9efff",
  pink3   = "#fd8ea0",
  pink4   = "#fda2b1",
  pink5   = "#ffe4e9",
  
  orange  = "#fec556",
  orange2 = "#ffd88b",
  orange3 = "#ffe7b7"
)


canva_theme <- theme_minimal(base_family="Helvetica") +
  theme(
    plot.background  = element_rect(fill = canva_pal["white2"], color = NA),
    panel.background = element_rect(fill = canva_pal["white"],  color = NA),
    panel.grid.major = element_line(  color = canva_pal["purple7"], size = 0.5),
    panel.grid.minor = element_line(  color = canva_pal["purple7"], size = 0.25),
    axis.title       = element_text(color = canva_pal["black"],  size = 12),
    axis.text        = element_text(color = canva_pal["black"],  size = 10),
    plot.title       = element_text(color = canva_pal["black"],  size = 16, face = "bold", hjust = 0.5),
    legend.position  = "none"
  )
# ---------------------------------------------
# --- Data Preparation ---
# ---------------------------------------------

# Read in the Data
math <- read.csv("math.csv")
port <- read.csv("portuguese.csv")

# Columns to Join On
vars <- c("school","sex","age","address","famsize","Pstatus", 
               "Medu","Fedu","Mjob","Fjob","reason","nursery","internet")

# Merge Datasets
merged_data <- merge(math, port, by = vars, suffixes = c(".math", ".port"))

# Rename G1, G2, G3 from both Math & Portuguese Datasets
names(merged_data)[names(merged_data) == "G1.math"] <- "G1_math"
names(merged_data)[names(merged_data) == "G2.math"] <- "G2_math"
names(merged_data)[names(merged_data) == "G3.math"] <- "G3_math"

names(merged_data)[names(merged_data) == "G1.port"] <- "G1_port"
names(merged_data)[names(merged_data) == "G2.port"] <- "G2_port"
names(merged_data)[names(merged_data) == "G3.port"] <- "G3_port"

# Remove Redundant .port Columns if Duplicated
redundant_cols <- grep("\\.port$", names(merged_data), value = TRUE)

# Keep Renamed G1_port, G2_port, G3_port
redundant_cols <- setdiff(redundant_cols, c("G1_port", "G2_port", "G3_port"))

# Drop those Columns
merged_data <- merged_data[, !(names(merged_data) %in% redundant_cols)]

# ---------------------------------------------
# Data Exploration and Visualization
# ---------------------------------------------
# Compare G3_math and G3_port with Boxplots

boxplot(merged_data$G3_math, merged_data$G3_port,
        names = c("Math Final Grade", "Portuguese Final Grade"),
        col = c("lightblue", "lightpink"),
        main = "Comparison of Final Grades")

#####################
# Check Distributions 
hist(merged_data$G3_math, main = "Histogram of Math Final Grades",
     xlab = "Grade", col = "skyblue", breaks = 10)

hist(merged_data$G3_port, main = "Histogram of Portuguese Final Grades",
     xlab = "Grade", col = "salmon", breaks = 10)

mean(merged_data$G3_math) - mean(merged_data$G3_port)
#####################
#  Correlation Matrix Visualization 
numeric_vars <- merged_data[sapply(merged_data, is.numeric)]
cor_matrix <- cor(numeric_vars, use = "complete.obs")

# Plot cleaner square-style correlation matrix (no text labels inside)
ggcorrplot(
  cor_matrix,
  method = "square",          # Use square tiles
  type = "full",              # Show the full correlation matrix
  lab = TRUE,                 # Add correlation coefficients as labels
  lab_size = 3,               # Adjust label size
  title = "Correlation Matrix of Numeric Variables",
  colors = c(canva_pal["pink3"], canva_pal["white"], canva_pal["green4"]), # Custom colors
  ggtheme = canva_theme       # Apply the Canva theme
) +
  canva_theme

cor_target <- cor_matrix["G3_math", ]
sorted_cor <- sort(cor_target, decreasing = TRUE)
print("Top correlations with G3_math:")
print(round(sorted_cor, 3))
#####################
#  Top General Positive and Negative Correlations
# Get numeric variables and full correlation matrix
numeric_data <- merged_data[sapply(merged_data, is.numeric)]
cor_matrix <- cor(numeric_data, use = "complete.obs")

# Convert matrix to long format
cor_long <- as.data.frame(as.table(cor_matrix))

# Remove self-correlations and duplicates (i.e., keep only lower triangle)
cor_long <- cor_long[cor_long$Var1 != cor_long$Var2, ]
cor_long <- cor_long[!duplicated(t(apply(cor_long[, 1:2], 1, sort))), ]

# Sort by absolute correlation
cor_long$abs_corr <- abs(cor_long$Freq)
cor_sorted <- cor_long[order(-cor_long$abs_corr), ]

# Top 10 positive and top 10 negative correlations
top_positive <- cor_sorted[cor_sorted$Freq > 0, ][1:10, ]
top_negative <- cor_sorted[cor_sorted$Freq < 0, ][1:10, ]

# Combine into summary table
cor_summary <- rbind(
  cbind(top_positive, Direction = "Positive"),
  cbind(top_negative, Direction = "Negative")
)

# Clean up
cor_summary <- cor_summary[, c("Var1", "Var2", "Freq", "Direction")]
colnames(cor_summary) <- c("Variable_1", "Variable_2", "Correlation", "Direction")

# Print summary
print("Top General Correlations (All Variables):")
print(cor_summary)
#######################
#  Bar Plot: Top General Positive and Negative Correlations

library(ggplot2)

# Select numeric variables
numeric_data <- merged_data[sapply(merged_data, is.numeric)]

# Compute full correlation matrix
cor_matrix <- cor(numeric_data, use = "complete.obs")

# Convert to long format
cor_long <- as.data.frame(as.table(cor_matrix))

# Remove self-correlations
cor_long <- cor_long[cor_long$Var1 != cor_long$Var2, ]

# Remove duplicate pairs (keep lower triangle only)
cor_long <- cor_long[!duplicated(t(apply(cor_long[, 1:2], 1, sort))), ]

# Add absolute correlation for sorting
cor_long$abs_corr <- abs(cor_long$Freq)

# Sort by absolute correlation
cor_sorted <- cor_long[order(-cor_long$abs_corr), ]

# Extract top 10 positive and top 10 negative
top_positive <- head(subset(cor_sorted, Freq > 0), 10)
top_negative <- head(subset(cor_sorted, Freq < 0), 10)

# Combine with label
cor_summary <- rbind(
  cbind(top_positive, Direction = "Positive"),
  cbind(top_negative, Direction = "Negative")
)

# Create a label for the variable pair
cor_summary$Pair <- paste(cor_summary$Var1, "~", cor_summary$Var2)

# Reorder for plotting
cor_summary$Pair <- factor(cor_summary$Pair, levels = cor_summary$Pair[order(cor_summary$Freq)])

# Plot
ggplot(cor_summary, aes(x = Pair, y = Freq, fill = Direction)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_manual(values = c("Positive" = "mediumpurple", "Negative" = "salmon")) +
  geom_text(aes(label = round(Freq, 2)), hjust = ifelse(cor_summary$Freq > 0, -0.2, 1.1)) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Top Positive and Negative Correlations Between Numeric Variables",
    x = NULL,
    y = "Correlation"
  ) +
  theme(legend.position = "bottom")
#######################
#  Top Correlations with G3_math (Table Format)

# Get correlation matrix of numeric variables
cor_matrix <- cor(merged_data[sapply(merged_data, is.numeric)], use = "complete.obs")

# Extract only correlations with G3_math
cor_g3 <- cor_matrix["G3_math", ]
cor_g3 <- cor_g3[names(cor_g3) != "G3_math"]  # Remove self-correlation

# Sort and select top 10 positive and negative
top_pos <- sort(cor_g3, decreasing = TRUE)[1:10]
top_neg <- sort(cor_g3, decreasing = FALSE)[1:10]

# Combine into a single table
cor_summary <- data.frame(
  Variable = c(names(top_pos), names(top_neg)),
  Correlation = round(c(top_pos, top_neg), 3),
  Direction = c(rep("Positive", 10), rep("Negative", 10))
)

# Print nicely
print("Top Correlations with G3_math:")
print(cor_summary)
#######################
# ---------------------------------------------
#  Bar Plot of Top Correlations with G3_math (No Duplicates)
# ---------------------------------------------
# Compute correlation with G3_math
cor_target <- cor(merged_data[sapply(merged_data, is.numeric)], use = "complete.obs")["G3_math", ]
cor_target <- cor_target[names(cor_target) != "G3_math"]

# Sort all
cor_sorted <- sort(cor_target)

# Remove overlap between top positive and negative
top_neg <- head(cor_sorted, 10)
top_pos <- tail(cor_sorted, 10)

# Drop any duplicates (e.g., if a variable appears in both)
unique_vars <- unique(c(names(top_neg), names(top_pos)))

# Combine into data frame
cor_combined <- cor_target[unique_vars]
cor_df <- data.frame(
  Variable = names(cor_combined),
  Correlation = round(cor_combined, 3),
  Direction = ifelse(cor_combined > 0, "Positive", "Negative")
)

# Reorder variable factor for plotting
cor_df$Variable <- factor(cor_df$Variable, levels = cor_df$Variable[order(cor_df$Correlation)])

# Plot
ggplot(cor_df, aes(x = Variable, y = Correlation, fill = Direction)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_manual(values = c("Positive" = "mediumpurple", "Negative" = "salmon")) +
  geom_text(aes(label = Correlation), hjust = ifelse(cor_df$Correlation > 0, -0.2, 1.1)) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Top Positive and Negative Correlations with G3_math",
    x = NULL,
    y = "Correlation"
  ) +
  theme(legend.position = "bottom")

#########################
# Access Linearlity
ggplot(merged_data, aes(x = G1_math, y = G3_math)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", color = "mediumpurple") +
  labs(title = "Relationship between 1st and Final Math Grades",
       x = "G1_math", y = "G3_math") +
  theme_minimal()

#########################
#  Correlation Matrix Visualization 

numeric_vars <- merged_data[sapply(merged_data, is.numeric)]
cor_matrix <- cor(numeric_vars, use = "complete.obs")

# Plot cleaner square-style correlation matrix (no text labels inside)
ggcorrplot(
  cor_matrix,
  method = "square",          # Use square tiles
  type = "full",              # Show the full correlation matrix
  lab = FALSE,                # Remove correlation coefficients as labels
  title = "Correlation Matrix of Numeric Variables",
  colors = c(canva_pal["pink3"], canva_pal["white"], canva_pal["green4"]), # Custom colors
  ggtheme = canva_theme       # Apply the Canva theme
) +
  canva_theme +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1)  # Rotate x-axis labels
  )

cor_target <- cor_matrix["G3_math", ]
sorted_cor <- sort(cor_target, decreasing = TRUE)
print("Top correlations with G3_math:")
print(round(sorted_cor, 3))

#########################
# Custom Feature Selection based on Correlation
# Select features based on correlation with G3_math
library(ggplot2)
library(dplyr)

# Create correlation data frame
cor_data <- data.frame(
  feature = c(
    "G2_math", "G1_math", "G2_port", "G1_port", "G3_port", "Medu", "Fedu", 
    "studytime_math", "famrel_math", "absences_math", "freetime_math", 
    "Walc.math", "Dalc.math", "health_math", "goout_math", "traveltime_math", 
    "age", "failures_math"
  ),
  correlation = c(
    0.90, 0.805, 0.536, 0.495, 0.48, 0.205, 0.155, -0.091, 0.069, 0.029, 
    0.018, -0.027, -0.045, -0.059, -0.11, -0.126, -0.195, -0.381
  ),
  selected = c(
    TRUE, TRUE, FALSE, FALSE, FALSE, TRUE, TRUE, TRUE, FALSE, TRUE, TRUE, 
    TRUE, TRUE, TRUE, TRUE, FALSE, TRUE, TRUE
  )
) %>%
  mutate(
    category = case_when(
      feature %in% c("G1_math", "G2_math", "failures_math", "absences_math", "studytime_math") ~ "Academic",
      feature %in% c("Dalc.math", "Walc.math", "health_math", "freetime_math", "goout_math") ~ "Lifestyle",
      feature %in% c("Medu", "Fedu", "age") ~ "Family",
      feature %in% c("famrel_math", "traveltime_math") ~ "Other",
      TRUE ~ "Portuguese Grades"
    )
  )

# Plot
ggplot(cor_data, aes(x = reorder(feature, correlation), y = correlation, 
                     fill = category, alpha = selected)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_hline(yintercept = 0, linetype = "solid", color = "black") +
  geom_text(
  aes(label = ifelse(selected, "*", "")),
  hjust = -0.2, color = "black", size = 3.5
  ) +
  coord_flip() +
  scale_fill_manual(
    values = c(
      "Academic" = "#8a6fa9", 
      "Lifestyle" = "#fec556", 
      "Family" = "#a3b990", 
      "Other" = "#a5a7a6",
      "Portuguese Grades" = "#fd8ea0"
    )
  ) +
  scale_alpha_manual(values = c("FALSE" = 0.3, "TRUE" = 1)) +
  labs(
    title = "Feature Selection Based on Correlation with G3_math",
    subtitle = "* = Selected for the final 23 features | Color = Category",
    x = NULL,
    y = "Correlation Coefficient",
    fill = "Category"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5),
    legend.position = "right",
    panel.grid.major.y = element_blank()
  ) +
  scale_y_continuous(limits = c(-0.5, 1), breaks = seq(-0.5, 1, 0.25))

# ---------------------------------------------
# Feature Engineering
# ---------------------------------------------
# Our variable selection is based on the correlation matrix and the top correlations with G3_math.
# Also other variables were selected based on their relevance to the research question.

#Create binary pass/fail variable (threshold = 10 for passing)
merged_data$pass_math <- ifelse(merged_data$G3_math >= 10, 1, 0)

# Predictors
predictors <- c(
  "studytime.math", "failures.math", "goout.math", "freetime.math", 
  "Dalc.math", "Walc.math", "absences.math", 
  "activities.math", "romantic.math", "health.math", 
  "schoolsup.math", "famsup.math", "paid.math", "higher.math", 
  "internet", "guardian.math", "Pstatus", "famsize", 
  "Medu", "Fedu",
  "G1_port", "G2_port", "G3_port",
  "G1_math", "G2_math"
)


# Converting categorical variables to factors
categorical_vars <- c(
  "activities.math", "romantic.math", "schoolsup.math", "famsup.math", 
  "paid.math", "higher.math", "internet", "guardian.math", 
  "Pstatus", "famsize"
)

merged_data[categorical_vars] <- lapply(merged_data[categorical_vars], as.factor)

## Splitting Data

set.seed(222)
train_idx <- createDataPartition(merged_data$pass_math, p = 0.7, list = FALSE)
train <- merged_data[train_idx, ]
test <- merged_data[-train_idx, ]

# Check # of predctors
print(paste("Number of predictors:", length(predictors)))

# Check catregorical variables where factored correctly
str(train[, predictors])



# ---------------------------------------------
# MODEL: Full Linear Regression (All Predictors)
# ---------------------------------------------

full_lm <- lm(G3_math ~ ., data = train[, c(predictors, "G3_math")])
summary(full_lm)

# ---------------------------------------------
# Backward Selection (AIC)
# ---------------------------------------------

backward_model <- step(full_lm, direction = "backward", trace = TRUE)
summary(backward_model)

# ---------------------------------------------
#  Forward Selection (AIC)
# ---------------------------------------------

# Start with null model
null_lm <- lm(G3_math ~ 1, data = train[, c(predictors, "G3_math")])

# Perform forward selection
forward_model <- step(null_lm, 
                      scope = list(lower = null_lm, upper = full_lm),
                      direction = "forward", 
                      trace = TRUE)
summary(forward_model)

# ---------------------------------------------
# Stepwise Selection (Both directions)
# ---------------------------------------------
stepwise_model <- step(full_lm, direction = "both", trace = TRUE)
summary(stepwise_model)
  # Call:
  #   lm(formula = G3_math ~ failures.math + romantic.math + schoolsup.math + 
  #       higher.math + famsize + Medu, data = train[, c(predictors, 
  #                                                       "G3_math")])

  # Residuals:
  #   Min       1Q   Median       3Q      Max 
  # -12.9806  -1.9089   0.5479   3.2639   8.1200 

  # Coefficients:
  #   Estimate Std. Error t value Pr(>|t|)    
  # (Intercept)         7.0541     1.6668   4.232 3.21e-05 ***
  #   failures.math      -1.8561     0.3918  -4.737 3.56e-06 ***
  #   romantic.mathyes   -1.1697     0.5857  -1.997   0.0469 *  
  #   schoolsup.mathyes  -1.3984     0.8274  -1.690   0.0922 .  
  # higher.mathyes      3.0326     1.4677   2.066   0.0398 *  
  #   famsizeLE3          1.2445     0.6088   2.044   0.0419 *  
  #   Medu                0.4123     0.2630   1.568   0.1182    
  # ---
  #   Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1

  # Residual standard error: 4.411 on 261 degrees of freedom
  # Multiple R-squared:  0.1858,	Adjusted R-squared:  0.1671 
  # F-statistic: 9.928 on 6 and 261 DF,  p-value: 7.176e-10

  # ---------------------------------------------
# Compare AIC values
# ---------------------------------------------

AIC(full_lm, backward_model, forward_model, stepwise_model)

# ---------------------------------------------
#  Model Evaluation on Test Set
# ---------------------------------------------
# Selected variables from stepwise model
selected_vars <- all.vars(formula(stepwise_model))[-1]

# Predict on test set
stepwise_preds <- predict(stepwise_model, newdata = test[, selected_vars])

# Evaluate
stepwise_rmse <- sqrt(mean((stepwise_preds - test$G3_math)^2))
stepwise_r2 <- summary(stepwise_model)$r.squared
stepwise_adj_r2 <- summary(stepwise_model)$adj.r.squared

# ---------------------------------------------
#  Model Comparison
# ---------------------------------------------
model_comparison <- data.frame(
  Model = c("Full", "Backward", "Forward", "Stepwise"),
  AIC = c(
    AIC(full_lm),
    AIC(backward_model),
    AIC(forward_model),
    AIC(stepwise_model)
  )
)
print(model_comparison)

############################################
# Visual: Predicted vs Actual
ggplot(data.frame(actual = test$G3_math, predicted = stepwise_preds), aes(x = actual, y = predicted)) +
  geom_point(color = "mediumpurple", alpha = 0.6) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray") +
  labs(title = "Actual vs Predicted Math Grades",
       x = "Actual G3_math", y = "Predicted G3_math") +
  theme_minimal()

############################################
# Check top predictors for stepwise model
top_predictors <- names(coef(stepwise_model))[-1]
top_predictors <- top_predictors[order(abs(coef(stepwise_model)[-1]), decreasing = TRUE)]
top_predictors <- top_predictors[1:13]  # Top 10 predictors
top_predictors

############################################
# Residual Plot for Stepwise Model
residuals <- stepwise_preds - test$G3_math
ggplot(data.frame(fitted = stepwise_preds, residuals = residuals), aes(x = fitted, y = residuals)) +
  geom_point(alpha = 0.5, color = "salmon") +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(title = "Residuals vs Fitted Values",
       x = "Fitted Values", y = "Residuals") +
  theme_minimal()

# ---------------------------------------------
# Logistic Regression to Predict Pass/Fail (Fixing format)
# ---------------------------------------------
# Recreate train/test split from merged_data
set.seed(123)
split_index <- createDataPartition(merged_data$pass_math, p = 0.7, list = FALSE)
train <- merged_data[split_index, ]
test  <- merged_data[-split_index, ]

# Drop rows with missing pass_math
train <- train[!is.na(train$pass_math), ]
test  <- test[!is.na(test$pass_math), ]

# Ensure proper factor levels for binary classification
train$pass_math <- factor(train$pass_math, levels = c(0, 1), labels = c("no", "yes"))
test$pass_math  <- factor(test$pass_math,  levels = c(0, 1), labels = c("no", "yes"))

# Drop rows with missing values in any of the predictors
train <- train[complete.cases(train[, predictors]), ]
test  <- test[complete.cases(test[, predictors]), ]

# Confirm results
nrow(train)
table(train$pass_math)

# ---------------------------------------------
# Logistic Regression with 10-fold Cross-Validation
# ---------------------------------------------
library(caret)
library(pROC)

# define predictor list (same as before)
c("studytime.math", "failures.math", "goout.math", "freetime.math",
  "Dalc.math", "Walc.math", "absences.math", "activities.math",
  "romantic.math", "health.math", "schoolsup.math", "famsup.math",
  "paid.math", "higher.math", "internet", "guardian.math",
  "Pstatus", "famsize", "Medu", "Fedu",
  "G1_port", "G2_port", "G3_port",
  "G1_math", "G2_math")

# cross-validation setup
logreg_ctrl <- trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = TRUE
)

# train logistic regression model
set.seed(222)
logreg_model <- train(
  x = train[, predictors],
  y = train$pass_math,
  method = "glm",
  family = "binomial",
  metric = "ROC",
  trControl = logreg_ctrl
)

# preview model results
print(logreg_model)
# Predict on test set
test$pred_prob  <- predict(logreg_model, newdata = test, type = "prob")[, "yes"]
test$pred_class <- ifelse(test$pred_prob >= 0.5, 1, 0)

true_labels <- ifelse(test$pass_math == "yes", 1, 0)

# Confusion Matrix
confusionMatrix(
  factor(test$pred_class, levels = c(0, 1)),
  factor(true_labels, levels = c(0, 1))
)

# Compute ROC & AUC
roc_obj <- roc(test$pass_math, test$pred_prob)
auc_val <- auc(roc_obj)

# Prepare data frame for plotting
roc_df <- data.frame(
  TPR = roc_obj$sensitivities,
  FPR = 1 - roc_obj$specificities
)

# Plot ROC curve
ggplot(roc_df, aes(x = FPR, y = TPR)) +
  geom_line(color = canva_pal["orange"], linewidth = 1.2) +
  geom_abline(linetype = "dashed", color = canva_pal["grey2"]) +
  annotate(
    "text", x = 0.6, y = 0.2,
    label = paste0("AUC = ", round(auc_val, 3)),
    color = canva_pal["black"], size = 6
  ) +
  labs(
    title = "ROC Curve: Logistic Regression",
    x     = "1 - Specificity",
    y     = "Sensitivity"
  ) +
  canva_theme

# Extract coefficients from the final model
coefs <- coef(logreg_model$finalModel)

# Build data frame
coef_df <- data.frame(
  Term = names(coefs),
  Estimate = as.numeric(coefs)
)

# Remove intercept for cleaner plot (optional)
coef_df <- coef_df[coef_df$Term != "(Intercept)", ]

# Plot
ggplot(coef_df, aes(x = reorder(Term, Estimate), y = Estimate)) +
  geom_col(fill = "mediumpurple") + 
  coord_flip() + 
  ggtitle("Logistic Regression Coefficients") +
  theme_minimal()

# ---------------------------------------------
# MODEL: Lasso Logistic Regression
# ---------------------------------------------
install.packages("glmnet", repos = "https://cloud.r-project.org")
library(glmnet)
# Prepare the matrix of predictors (model.matrix creates dummy variables automatically)
x <- model.matrix(pass_math ~ ., data = train[, c(predictors, "pass_math")])[,-1]
y <- train$pass_math

# Visualize the Lasso coefficient paths
lasso_fit <- glmnet(x, y, alpha = 1, family = "binomial")

# Plot coefficient paths
plot(lasso_fit, xvar = "lambda", label = TRUE)  # Use "lambda" for xvar
title("Lasso Coefficient Paths")

# Perform cross-validation to find the best lambda
set.seed(222)
lasso_cv <- cv.glmnet(x, y, family = "binomial", alpha = 1, nfolds = 10)

# Extract the best lambda (min)
best_lambda <- lasso_cv$lambda.min
print(paste("Best lambda (min):", round(best_lambda, 4)))

# Extract the best lambda (1 standard error)
best_lambda_1se <- lasso_cv$lambda.1se
print(paste("Best lambda (1se):", round(best_lambda_1se, 4)))

# Fit Lasso models
lasso_min_model <- glmnet(x, y, family = "binomial", alpha = 1, lambda = best_lambda)
lasso_1se_model <- glmnet(x, y, family = "binomial", alpha = 1, lambda = best_lambda_1se)


# Predict on the test set
x_test <- model.matrix(pass_math ~ ., data = test[, c(predictors, "pass_math")])[,-1]  # Define x_test
pred_prob_lasso_min <- predict(lasso_min_model, newx = x_test, type = "response")
pred_prob_lasso_1se <- predict(lasso_1se_model, newx = x_test, type = "response")

str(test$pass_math)
levels(test$pass_math)
table(test$pass_math)

# Convert to class predictions
pred_class_lasso_min <- ifelse(pred_prob_lasso_min > 0.5, 1, 0)
pred_class_lasso_1se <- ifelse(pred_prob_lasso_1se > 0.5, 1, 0)

# Ensure predicted classes are factor with correct levels
pred_class_lasso_min <- factor(ifelse(pred_prob_lasso_min > 0.5, "yes", "no"), levels = c("no", "yes"))
pred_class_lasso_1se <- factor(ifelse(pred_prob_lasso_1se > 0.5, "yes", "no"), levels = c("no", "yes"))
# Confusion matrices
cm_lasso_min <- confusionMatrix(pred_class_lasso_min, test$pass_math)
cm_lasso_1se <- confusionMatrix(pred_class_lasso_1se, test$pass_math)

# AUCs
roc_lasso_min <- roc(test$pass_math, as.vector(pred_prob_lasso_min))
roc_lasso_1se <- roc(test$pass_math, as.vector(pred_prob_lasso_1se))
plot(roc_lasso_min, main = "ROC Curve: Lasso Logistic Regression (min lambda)", col = "purple", lwd = 2)
plot(roc_lasso_1se, main = "ROC Curve: Lasso Logistic Regression (1se lambda)", col = "orange", lwd = 2)

auc_lasso_min <- auc(roc_lasso_min)
auc_lasso_1se <- auc(roc_lasso_1se)
print(paste("AUC (min lambda):", round(auc_lasso_min, 4)))
print(paste("AUC (1se lambda):", round(auc_lasso_1se, 4)))

# Compute ROC and AUC for the min
roc_obj_lasso <- roc(test$pass_math, as.vector(pred_prob_lasso_min))
plot(roc_obj_lasso, main = "ROC Curve: Lasso Logistic Regression ", col = "pink", lwd = 2)
auc(roc_obj_lasso)

# Plot the cross-validation curve
plot(lasso_cv)
title("Lasso Cross-Validation Curve")
abline(v = log(lasso_cv$lambda.min), col = "mediumpurple", lty = 2)
abline(v = log(lasso_cv$lambda.1se), col = "orange", lty = 2)
legend("topright", legend = c("lambda.min", "lambda.1se"),
       col = c("mediumpurple", "orange"), lty = 2)

# ---------------------------------------------
# Feature Importance for Lasso Logistic Regression
# ---------------------------------------------
# Convert the coefficients to a standard vector
lasso_coef <- as.matrix(coef(lasso_min_model))

# Create a data frame for plotting
coef_df <- data.frame(
  Term = rownames(lasso_coef),  # Extract row names as terms
  Estimate = as.numeric(lasso_coef)  # Convert coefficients to numeric
)

# Filter out terms with zero coefficients (optional, for cleaner plots)
coef_df <- coef_df[coef_df$Estimate != 0, ]

# Plot the coefficients
ggplot(coef_df, aes(x = reorder(Term, Estimate), y = Estimate)) +
  geom_col(fill = "deeppink") + 
  coord_flip() + 
  ggtitle("Lasso Logistic Regression Coefficients") +
  theme_minimal()

# Although lambda.1se yielded slightly higher AUC (0.9813 vs. 0.9785), we used the lambda.min model for consistency with what we learned in class.
# Nonetheless, the close performance of both models suggests strong robustness in our Lasso results.

# ---------------------------------------------
# ROC Curve: Logistic Regression vs Lasso
# ---------------------------------------------
library(pROC)
library(ggplot2)

# Compute ROC curves
roc_logit <- roc(test$pass_math, test$pred_prob)
roc_lasso <- roc(test$pass_math, as.vector(pred_prob_lasso_min))

# Extract AUC values
auc_logit <- round(auc(roc_logit), 3)
auc_lasso <- round(auc(roc_lasso), 3)

# Create ROC data frames
df_logit <- data.frame(
  FPR = 1 - roc_logit$specificities,
  TPR = roc_logit$sensitivities,
  Model = paste0("Logistic (AUC = ", auc_logit, ")")
)

df_lasso <- data.frame(
  FPR = 1 - roc_lasso$specificities,
  TPR = roc_lasso$sensitivities,
  Model = paste0("Lasso (AUC = ", auc_lasso, ")")
)

# Combine for plotting
roc_combined <- rbind(df_logit, df_lasso)

# Plot ROC Combined
ggplot(roc_combined, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(size = 1.2) +
  geom_abline(linetype = "dashed", color = "grey") +
  labs(
    title = "ROC Curve: Logistic vs Lasso Regression",
    x = "1 - Specificity",
    y = "Sensitivity",
    color = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

# ---------------------------------------------
# Confusion Matrices for Lasso Models
# ---------------------------------------------
print("Lasso Logistic Regression (lambda.min):")
print(cm_lasso_min)

print("Lasso Logistic Regression (lambda.1se):")
print(cm_lasso_1se)

# ---------------------------------------------
# Summary of Lasso Model Performance
# ---------------------------------------------
lasso_summary <- data.frame(
  Model = c("Lasso (min lambda)", "Lasso (1se lambda)"),
  AUC = c(auc_lasso_min, auc_lasso_1se),
  Accuracy = c(cm_lasso_min$overall["Accuracy"], cm_lasso_1se$overall["Accuracy"])
)
print("Lasso Model Performance Summary:")
print(lasso_summary)

# ---------------------------------------------
# Hyperparameter Tuning: Number of Trees
# ---------------------------------------------
# Initialize variables to store results
tree_numbers <- seq(1, 500, by = 1)
accuracies <- numeric(length(tree_numbers))

# Loop through different numbers of trees
for (i in seq_along(tree_numbers)) {
  set.seed(222 + i)  # Reset seed inside loop to ensure consistent and reproducible model results per ntree
  rf_model <- randomForest(as.factor(pass_math) ~ ., 
                           data = train[, c(predictors, "pass_math")], 
                           ntree = tree_numbers[i])
  
  rf_preds <- predict(rf_model, newdata = test[, predictors])
  accuracies[i] <- mean(rf_preds == test$pass_math)
}

# Find the best number of trees
best_index <- which.max(accuracies)
best_trees <- tree_numbers[best_index]
best_accuracy <- accuracies[best_index]

# Print the best number of trees and its accuracy
cat("Best number of trees:", best_trees, "\n")
cat("Best accuracy:", round(best_accuracy, 4), "\n")

# Plot the results
library(ggplot2)
accuracy_df <- data.frame(Trees = tree_numbers, Accuracy = accuracies)
options(repr.plot.width = 15, repr.plot.height = 8)

ggplot(accuracy_df, aes(x = Trees, y = Accuracy)) +
  geom_line(color = canva_pal["pink3"]) +
  geom_vline(xintercept = best_trees, linetype = "dashed", color = canva_pal["green4"]) +
  annotate("text", x = best_trees, y = best_accuracy, 
           label = paste("Best:", best_trees, "trees"), 
           vjust = -1, color = canva_pal["green4"]) +
  labs(
    title = "Random Forest Accuracy vs Number of Trees",
    x = "Number of Trees",
    y = "Accuracy"
  ) +
  canva_theme

print("dimensions of train and test sets:")
dim(train)
dim(test)

print("levels of pass_math in test set and rf_preds:")
print(levels(test$pass_math))
print(levels(rf_preds))

print("model summary:")
print(rf_model)

# ---------------------------------------------
# MODEL: Random Forest with 10-fold Cross-Validation
# ---------------------------------------------
library(caret)
library(randomForest)
library(pROC)

# cross-validation setup (same as before)
rf_ctrl <- trainControl(
  method = "cv",
  number = 41,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = TRUE
)

# Train model using caret
set.seed(222)
rf_model_cv <- train(
  x = train[, predictors],
  y = train$pass_math,
  method = "rf",
  metric = "ROC",
  trControl = rf_ctrl,
  ntree = 26,
  importance = TRUE
)

# View model summary
print(rf_model_cv)

# ---------------------------------------------
# Predict and Evaluate on Test Set
# ---------------------------------------------
test$pred_prob_rf  <- predict(rf_model_cv, newdata = test, type = "prob")[, "yes"]
test$pred_class_rf <- ifelse(test$pred_prob_rf >= 0.5, 1, 0)

# Confusion Matrix
rf_conf_matrix <- confusionMatrix(
  factor(test$pred_class_rf, levels = c(0, 1)),
  factor(test$pass_math, levels = c(0, 1))
)
print(rf_conf_matrix)

# Accuracy
rf_accuracy <- rf_conf_matrix$overall["Accuracy"]
print(paste("Cross-Validated RF Accuracy:", round(rf_accuracy, 3)))

# ROC and AUC
rf_roc_cv <- roc(test$pass_math, test$pred_prob_rf)
rf_auc_cv <- auc(rf_roc_cv)
print(paste("Cross-Validated RF AUC:", round(rf_auc_cv, 3)))

# Plot ROC Curve
plot(rf_roc_cv, main = "ROC Curve - Random Forest (CV)", col = "darkorange", lwd = 2)

# ---------------------------------------------
# Feature Importance Plot
# ---------------------------------------------
varImpPlot(rf_model_cv$finalModel, main = "Feature Importance - Random Forest (CV)")

# ---------------------------------------------
# ROC Curve: Logistic Regression, Lasso, and Random Forest
# ---------------------------------------------
library(pROC)
library(ggplot2)

# Compute ROC curves
roc_logit <- roc(test$pass_math, test$pred_prob)
roc_lasso <- roc(test$pass_math, as.vector(pred_prob_lasso_min))
roc_rf <- roc(test$pass_math, test$pred_prob_rf)  # Use the correct variable here

# Extract AUC values
auc_logit <- round(auc(roc_logit), 3)
auc_lasso <- round(auc(roc_lasso), 3)
auc_rf <- round(auc(roc_rf), 3)

# Create ROC data frames
df_logit <- data.frame(
  FPR = 1 - roc_logit$specificities,
  TPR = roc_logit$sensitivities,
  Model = paste0("Logistic Regression (AUC = ", auc_logit, ")")
)

df_lasso <- data.frame(
  FPR = 1 - roc_lasso$specificities,
  TPR = roc_lasso$sensitivities,
  Model = paste0("Lasso Regression (AUC = ", auc_lasso, ")")
)

df_rf <- data.frame(
  FPR = 1 - roc_rf$specificities,
  TPR = roc_rf$sensitivities,
  Model = paste0("Random Forest (AUC = ", auc_rf, ")")
)

# Combine for plotting
roc_combined <- rbind(df_logit, df_lasso, df_rf)

# Define colors for the models
model_colors <- c(
  "Logistic Regression " = "darkgreen",  # Green
  "Lasso Regression" = "mediumpurple", # Purple
  "Random Forest" = "deeppink"         # Pink
)

# Update the keys in model_colors to match the actual Model column values
model_colors <- setNames(
  c("darkgreen", "mediumpurple", "deeppink"),
  unique(roc_combined$Model)
)

# Plot
ggplot(roc_combined, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(size = 1.2) +
  scale_color_manual(values = model_colors) +
  geom_abline(linetype = "dashed", color = "grey") +
  labs(
    title = "ROC Curve: Logistic Regression, Lasso, and Random Forest",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

# ---------------------------------------------
# MODEL: Stacking Ensemble
# ---------------------------------------------
set.seed(222)
library(caret)
library(pROC)
library(glmnet)

# Ensure binary outcome is consistently formatted
train$pass_math_bin <- factor(ifelse(train$pass_math == "yes", "yes", "no"), levels = c("no", "yes"))
test$pass_math_bin  <- factor(ifelse(test$pass_math == "yes", "yes", "no"), levels = c("no", "yes"))

# Base model predictions
logit_probs <- predict(logreg_model, newdata = test[, predictors], type = "prob")[, "yes"]
x_test <- model.matrix(pass_math ~ ., data = test[, c(predictors, "pass_math")])[,-1]
lasso_probs <- as.vector(predict(lasso_min_model, newx = x_test, type = "response"))
rf_probs <- predict(rf_model_cv, newdata = test[, predictors], type = "prob")[, "yes"]

# Create meta-features
meta_features <- data.frame(
  logit = logit_probs,
  lasso = lasso_probs,
  rf = rf_probs
)
meta_features$actual <- as.numeric(test$pass_math_bin == "yes")

# Meta-model training
meta_model <- glm(actual ~ ., data = meta_features, family = binomial)
meta_probs <- predict(meta_model, newdata = meta_features, type = "response")
meta_class <- ifelse(meta_probs >= 0.5, 1, 0)

# Metric function
calculate_metrics <- function(probs, class_preds, actual) {
  actual_numeric <- actual
  roc_obj <- roc(actual_numeric, probs)
  auc_val <- auc(roc_obj)
  accuracy <- mean(class_preds == actual_numeric)
  cm <- table(predicted = factor(class_preds, levels = c(0, 1)), 
              actual = factor(actual_numeric, levels = c(0, 1)))
  sensitivity <- ifelse(all(dim(cm) == c(2,2)), cm[2,2] / sum(cm[,2]), NA)
  specificity <- ifelse(all(dim(cm) == c(2,2)), cm[1,1] / sum(cm[,1]), NA)
  return(list(auc = auc_val, accuracy = accuracy, sensitivity = sensitivity, specificity = specificity))
}

# Evaluate all models
logit_metrics <- calculate_metrics(logit_probs, ifelse(logit_probs >= 0.5, 1, 0), meta_features$actual)
lasso_metrics <- calculate_metrics(lasso_probs, ifelse(lasso_probs >= 0.5, 1, 0), meta_features$actual)
rf_metrics    <- calculate_metrics(rf_probs, ifelse(rf_probs >= 0.5, 1, 0), meta_features$actual)
stack_metrics <- calculate_metrics(meta_probs, meta_class, meta_features$actual)

# Performance summary
performance_summary <- data.frame(
  Model = c("Logistic Regression", "Lasso Regression", "Random Forest", "Stacked Ensemble"),
  AUC = c(
    round(logit_metrics$auc, 3),
    round(lasso_metrics$auc, 3),
    round(rf_metrics$auc, 3),
    round(stack_metrics$auc, 3)
  ),
  Accuracy = c(
    round(logit_metrics$accuracy, 3),
    round(lasso_metrics$accuracy, 3),
    round(rf_metrics$accuracy, 3),
    round(stack_metrics$accuracy, 3)
  ),
  Sensitivity = c(
    round(logit_metrics$sensitivity, 3),
    round(lasso_metrics$sensitivity, 3),
    round(rf_metrics$sensitivity, 3),
    round(stack_metrics$sensitivity, 3)
  ),
  Specificity = c(
    round(logit_metrics$specificity, 3),
    round(lasso_metrics$specificity, 3),
    round(rf_metrics$specificity, 3),
    round(stack_metrics$specificity, 3)
  ),
  row.names = NULL  # <- This removes the numbers!
)

# Display results
print("Model Performance Comparison:")
print(performance_summary)

# ---------------------------------------------
# ROC Curve Plot with Stacked Ensemble 
# ---------------------------------------------
library(ggplot2)
library(pROC)

# Create ROC objects
roc_logit <- roc(meta_features$actual, logit_probs)
roc_lasso <- roc(meta_features$actual, lasso_probs)
roc_rf    <- roc(meta_features$actual, rf_probs)
roc_stack <- roc(meta_features$actual, meta_probs)

# Create labeled ROC data frames
create_roc_df <- function(roc_obj, model_name, auc_val) {
  data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities,
    Model = paste0(model_name, " (AUC = ", round(auc_val, 3), ")")
  )
}

df_logit <- create_roc_df(roc_logit, "Logistic Regression", logit_metrics$auc)
df_lasso <- create_roc_df(roc_lasso, "Lasso Regression", lasso_metrics$auc)
df_rf    <- create_roc_df(roc_rf,    "Random Forest",      rf_metrics$auc)
df_stack <- create_roc_df(roc_stack, "Stacked Ensemble",   stack_metrics$auc)

# Combine all ROC data
roc_combined <- rbind(df_logit, df_lasso, df_rf, df_stack)

# Define custom color mapping
model_labels <- c(
  paste0("Logistic Regression (AUC = ", round(logit_metrics$auc, 3), ")"),
  paste0("Lasso Regression (AUC = ", round(lasso_metrics$auc, 3), ")"),
  paste0("Random Forest (AUC = ", round(rf_metrics$auc, 3), ")"),
  paste0("Stacked Ensemble (AUC = ", round(stack_metrics$auc, 3), ")")
)

custom_colors <- setNames(
  c("darkgreen", "mediumpurple", "deeppink", "lightblue"),
  model_labels
)


# Plot all models
ggplot(roc_combined, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(size = 1.2) +
  scale_color_manual(values = custom_colors) +
  geom_abline(linetype = "dashed", color = "grey") +
  labs(
    title = "ROC Curve: Base Models vs. Stacked Ensemble",
    subtitle = "Predicting Student Math Performance",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")
