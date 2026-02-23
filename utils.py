# import matplotlib.pyplot as plt
# import seaborn as sns

# def plot_confusion_matrix(cm):
#     fig, ax = plt.subplots()
#     sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
#     ax.set_xlabel("Predicted")
#     ax.set_ylabel("Actual")
#     ax.set_title("Confusion Matrix")
#     return fig
import matplotlib.pyplot as plt


def plot_confusion_matrix(cm):

    # create figure
    fig, ax = plt.subplots()

    # show matrix values
    ax.imshow(cm)

    # add numbers inside boxes
    for i in range(len(cm)):
        for j in range(len(cm[0])):
            ax.text(j, i, cm[i][j], ha="center", va="center")

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    return fig
