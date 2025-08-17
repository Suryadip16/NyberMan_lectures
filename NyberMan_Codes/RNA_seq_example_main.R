# RNA-seq Example:

library(DESeq2)
library(ggplot2)
library(ggrepel)
library(dplyr)


setwd("C:/Users/dipak/Desktop/Riku/NyberMan")

counts_df = read.csv(file = "Colon_Cancer_vs_Ctrl_Raw_Counts.csv", row.names = 1)
meta_df = read.csv(file = "Colon_Cancer_vs_Ctrl_Metadata.csv", row.names = 1)

dds = DESeqDataSetFromMatrix(countData = counts_df,
                             colData = meta_df,
                             design = ~ Condition)

dds = dds[rowSums(counts(dds)) > 10, ]
nrow(dds)
vsd = vst(dds, blind = TRUE)  # Variance stabilizing transformation
pca_data = plotPCA(vsd, intgroup = "Condition", returnData = TRUE)
# Extract percentage variance explained
percentVar = round(100 * attr(pca_data, "percentVar"))

# Add sample names
# Create PCA plot with sample names and variance info
ggplot(pca_data, aes(x = PC1, y = PC2, color = Condition, label = rownames(pca_data))) +
  geom_point(size = 3) +
  geom_text_repel() +  # Add sample names
  xlab(paste0("PC1: ", percentVar[1], "% variance")) +  # Label PC1 with variance
  ylab(paste0("PC2: ", percentVar[2], "% variance")) +  # Label PC2 with variance
  ggtitle("PCA: Healthy Control vs Colon Adenocarcinoma") +
  theme_minimal()
levels(dds$Condition)


dds = DESeq(dds)
resultsNames(dds)

# Extract normalized counts
normalized_counts = counts(dds, normalized = TRUE)

# Convert to data frame
normalized_counts_df = as.data.frame(normalized_counts)

res = results(dds, contrast = c("Condition", "Cancer", "Control"))
res = res[order(res$pvalue, na.last = NA), ]
res_df = as.data.frame(res)
res_p_val_cut = subset(res_df, res_df$padj <= 0.05)


# Get top 25 upregulated genes
top_25_up = res_p_val_cut %>%
  filter(log2FoldChange >= 1.5 & padj <= 0.05) %>%
  arrange(padj) %>%
  head(25)

# Get top 25 downregulated genes
top_25_down = res_p_val_cut %>%
  filter(log2FoldChange <= -1.5 & padj <= 0.05) %>%
  arrange(padj) %>%
  head(25)

normalized_counts_df_up = subset(normalized_counts_df, rownames(normalized_counts_df) %in% 
                                   rownames(top_25_up))

normalized_counts_df_down = subset(normalized_counts_df, rownames(normalized_counts_df) %in% 
                                     rownames(top_25_down))
library(pheatmap)

# Convert data frame to matrix
heatmap_data_up = as.matrix(normalized_counts_df_up)

# Prepare annotation with matching rownames
annotation_col <- data.frame(
  Condition = c(rep("Control", 250), rep("Cancer", 250))
)
rownames(annotation_col) <- colnames(heatmap_data_up)  # must match column names of the matrix

# Plot heatmap
pheatmap(heatmap_data_up, 
         color = colorRampPalette(c("blue", "white", "red"))(100),
         cluster_rows = TRUE,
         cluster_cols = TRUE,
         scale = "row",
         show_rownames = TRUE,
         show_colnames = FALSE,
         annotation_col = annotation_col,
         main = "Heatmap of Top 25 Upregulated Genes")


# Convert data frame to matrix
heatmap_data_down = as.matrix(normalized_counts_df_down)

# Plot heatmap
pheatmap(heatmap_data_down, 
         color = colorRampPalette(c("blue", "white", "red"))(100),
         cluster_rows = TRUE,
         cluster_cols = TRUE,
         scale = "row",
         show_rownames = TRUE,
         show_colnames = FALSE,
         annotation_col = annotation_col,
         main = "Heatmap of Top 25 Downregulated Genes")


res_df$neg_logp_val = -log10(res_df$padj)
res_df$Expression = ifelse(res_df$log2FoldChange >= 1.5 & res_df$padj <= 0.05, "Upregulated",
                           ifelse(res_df$log2FoldChange <= -1.5 & 
                                    res_df$padj <= 0.05, "Downregulated", "Not Significant"))

volcano_plot = ggplot(res_df, aes(x=log2FoldChange, y=neg_logp_val, colour = Expression)) +
  geom_point() +
  scale_color_manual(values=c("red", "black", "blue")) +
  geom_vline(xintercept = c(-1.5, 1.5), linetype="dashed", color="darkgray") +  # Vertical fold-change cutoff lines
  geom_hline(yintercept = -log10(0.05), linetype="dashed", color="darkgray") +  # Horizontal p-value cutoff line
  labs(title="Volcano Plot", x="Log2 Fold Change", y="-log10(P-value)")

volcano_plot + ggtitle("DGEA of Control vs Colon Adenocarcinoma")


# Extract top 10 upregulated
top_up = res_df %>% filter(Expression == "Upregulated") %>%
  arrange(padj) %>% head(10)

# Extract top 10 downregulated
top_down = res_df %>% filter(Expression == "Downregulated") %>%
  arrange(padj) %>% head(10)

# Combine into one data frame for labeling
top_genes = bind_rows(top_up, top_down)

library(ggrepel)

volcano_plot +
  geom_point(data = top_genes, aes(x = log2FoldChange, y = neg_logp_val),
             color = "black", size = 2) +  # Highlight points
  geom_text_repel(data = top_genes, aes(x = log2FoldChange, y = neg_logp_val, label = rownames(top_genes)),
                  color = "black", size = 3, max.overlaps = Inf) +
  ggtitle("DGEA of Control vs Colon Adenocarcinoma – Labeled Top 10 Genes")


# Extract top 300 DE genes based on padj
top50_genes <- res_df %>%
  arrange(padj) %>%
  head(50) %>%
  rownames()


# top300_genes <- res_df %>%
#   as.data.frame() %>%
#   filter(padj < 0.05) %>%
#   arrange(desc(abs(log2FoldChange))) %>%
#   head(300) %>%
#   rownames()

# Subset normalized counts for those genes
ml_counts <- normalized_counts_df[top300_genes, ]  # genes x samples

# Transpose: samples as rows, genes as columns
ml_counts_t <- as.data.frame(t(ml_counts))

# Add Labels
ml_counts_t$Condition = c(rep("Control", 250), rep("Disease", nrow(ml_counts_t) - 250))

write.csv(ml_counts_t, "Colon_Cancer_ML_Top300.csv", row.names = TRUE)
