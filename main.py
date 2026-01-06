
import os
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk


# ****************** REDIMENSIONNEMENT DES IMAGES ********************

def resize_images(src_folder="dataset", dst_folder="dataset_resized", size=(256, 256)):
    os.makedirs(dst_folder, exist_ok=True)
    count = 0
    for filename in os.listdir(src_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
            src_path = os.path.join(src_folder, filename)  #construit le chemin complet
            dst_path = os.path.join(dst_folder, filename)
            img = cv2.imread(src_path)
            if img is None:
                continue
            # Conversion en RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Redimensionnement
            img_resized = cv2.resize(img_rgb, size)
            # Sauvegarder
            cv2.imwrite(dst_path, cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
            count += 1
    print(f" {count} images redimensionnées et converties en RGB.")



#  **************** CONSTRUCTION DES DESCRIPTEURS *****************

def build_descriptors(src_folder="dataset_resized", output_json="descripteurs.json", bins=16):
    descriptors = {}
    for filename in os.listdir(src_folder):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
            continue

        path = os.path.join(src_folder, filename)
        img = cv2.imread(path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        R, G, B = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]

        # Histogrammes complets (256 bins)
            # np.bincount(values, minlength=256) compte combien de fois chaque valeur (0,1,2,...,255) apparait
            # R.flatten() transforme la matrice en vecteur 1D contenant les valeurs entières [0..255]
            # astype(float) convertit en flottants pour la division ultérieure
        hist_R = np.bincount(R.flatten(), minlength=256).astype(float)
        hist_G = np.bincount(G.flatten(), minlength=256).astype(float)
        hist_B = np.bincount(B.flatten(), minlength=256).astype(float)

        # Normalisation
        hist_R /= hist_R.sum()
        hist_G /= hist_G.sum()
        hist_B /= hist_B.sum()

        # Réduction → histobine (16 bins)
           # np.add.reduceat : additionne les valeurs par tranches de 16
           # np.arange(0, 256, bin_size): crée une liste des indices de départ pour chaque bin
        bin_size = 256 // bins
        hist_R_small = np.add.reduceat(hist_R, np.arange(0, 256, bin_size))
        hist_G_small = np.add.reduceat(hist_G, np.arange(0, 256, bin_size))
        hist_B_small = np.add.reduceat(hist_B, np.arange(0, 256, bin_size))

        for h in [hist_R_small, hist_G_small, hist_B_small]:
            h /= h.sum()

        # Concaténer → vecteur 48
        descriptor_vector = np.hstack([hist_R_small, hist_G_small, hist_B_small]).tolist()   #  rassembler les trois canaux (R, G, B) en un seul vecteur unique qui représente toute l image
        descriptors[filename] = descriptor_vector

    with open(output_json, "w") as f:
        json.dump(descriptors, f)

    print(f" Descripteurs enregistrés dans {output_json} ({len(descriptors)} images).")


# ************************ MESURES DE DISTANCE **************************

def intersection(Q, I): return np.sum(np.minimum(Q, I))
def euclidean(Q, I): return np.sqrt(np.sum((Q - I) ** 2))
def chi_square(Q, I, eps=1e-10): return np.sum(((Q - I) ** 2) / (Q + I + eps))
def correlation(Q, I): return 1 - np.corrcoef(Q, I)[0, 1]



# ************************** RECHERCHE D’IMAGES SIMILAIRES ****************

# extraire le descripteur couleur (histogramme réduit, ou “histobine”) d’img requette 
def compute_histogram(img, bins=16, color_space="RGB"):
    # lire les images selon leur types
    if color_space == "HSV":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    elif color_space == "Lab":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    channels = cv2.split(img)
    hists = []
    for ch in channels:
        hist = np.bincount(ch.flatten(), minlength=256).astype(float)
        hist /= hist.sum()
        bin_size = 256 // bins
        hist_small = np.add.reduceat(hist, np.arange(0, 256, bin_size))
        hist_small /= hist_small.sum()
        hists.append(hist_small)
    return np.hstack(hists)

#comparer une image requête avec toutes les images de la base et retourner les plus similaires
def search_similar(query_path, bins, color_space, distance, db_descriptors):
    img = cv2.imread(query_path)
    if img is None:
        return []
    Q = compute_histogram(img, bins, color_space)
    results = []
    for name, vect in db_descriptors.items():
        I = np.array(vect)
        if distance == "Intersection":
            score = intersection(Q, I); reverse = True
        elif distance == "Euclidienne":
            score = euclidean(Q, I); reverse = False
        elif distance == "Chi²":
            score = chi_square(Q, I); reverse = False
        elif distance == "Corrélation":
            score = correlation(Q, I); reverse = False
        results.append((name, score))
    sorted_results = sorted(results, key=lambda x: x[1], reverse=reverse) # key=lambda x: x[1] → on trie en fonction du 2ᵉ élément du tuple (S)  # reverse=True → tri décroissant car plus le score est grand, plus les images sont similaires.
    return sorted_results[:5]


# ********************* AFFICHAGE DES RESULTATS *************************
def show_results(query_img, top_results, title="Résultats similaires"):
    plt.figure(figsize=(12, 4))
    plt.suptitle(title)
    plt.subplot(1, 6, 1)
    plt.imshow(cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB))
    plt.title("Requête")
    plt.axis("off")

    src_folder = "dataset_resized"
    for i, (name, _) in enumerate(top_results[:5], start=2):
        img_path = os.path.join(src_folder, name)
        img = cv2.imread(img_path)
        if img is not None:
            plt.subplot(1, 6, i)
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.title(f"{i-1}")
            plt.axis("off")
    plt.tight_layout()
    plt.show()


# ********************** INTERFACE TKINTER **************************

def run_gui():
    # Chargement descripteurs
    src_folder = "dataset_resized"
    descriptor_file = "descripteurs.json"
    with open(descriptor_file, "r") as f:
        db_descriptors = json.load(f)

    # --- Interface Tkinter ---
    root = tk.Tk()
    root.title("Projet CBIR")
    root.geometry("850x650")
    root.configure(bg="#d1daea")

    # Déclaration des variables
    bins_var = tk.StringVar(value="16")
    color_var = tk.StringVar(value="RGB")
    dist_var = tk.StringVar(value="Intersection")
    query_path = None

    # Cadre principal 
    main_frame = tk.Frame(root, bg="#d1daea")
    main_frame.pack(expand=True, fill="both", padx=40, pady=20)

    tk.Label(main_frame, text=" Recherche d'images similaires", font=("Arial", 16, "bold"), bg="#d1daea").pack(pady=20)

    #  Paramètres
    tk.Label(main_frame, text="Paramètres", font=("Arial", 13, "bold"), bg="#d1daea").pack(anchor="w", padx=10)

    frame_controls = tk.Frame(main_frame, bg="#dfe1e5", padx=20, pady=15)
    frame_controls.pack(pady=(0, 20), fill="x")

    tk.Label(frame_controls, text="Nombre de bins :", bg="#dfe1e5").grid(row=0, column=0, sticky="e", pady=8, padx=10)
    ttk.Combobox(frame_controls, textvariable=bins_var, values=["8", "16", "32"], width=12).grid(row=0, column=1, pady=8)

    tk.Label(frame_controls, text="Espace couleur :", bg="#dfe1e5").grid(row=1, column=0, sticky="e", pady=8, padx=10)
    ttk.Combobox(frame_controls, textvariable=color_var, values=["RGB", "HSV", "Lab"], width=12).grid(row=1, column=1, pady=8)

    tk.Label(frame_controls, text="Distance :", bg="#dfe1e5").grid(row=2, column=0, sticky="e", pady=8, padx=10)
    ttk.Combobox(frame_controls, textvariable=dist_var,
                 values=["Intersection", "Euclidienne", "Chi²", "Corrélation"], width=14).grid(row=2, column=1, pady=8)

    #  Boutons 
    btn_frame = tk.Frame(main_frame, bg="#d1daea")
    btn_frame.pack(pady=30)

    # Fonction : charger une image
    def load_image():
        nonlocal query_path
        query_path = filedialog.askopenfilename(title="Choisir une image requête",
                                                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if query_path:
            img = Image.open(query_path).resize((220, 220))
            img_tk = ImageTk.PhotoImage(img)
            label_img.config(image=img_tk)
            label_img.image = img_tk
            label_status.config(text=f" Image chargée : {os.path.basename(query_path)}", fg="green")

    # Fonction : lancer la recherche
    def run_search():
        if not query_path:
            label_status.config(text=" Aucune image requête chargée.", fg="red")
            return
        bins = int(bins_var.get())
        color_space = color_var.get()
        distance = dist_var.get()
        results = search_similar(query_path, bins, color_space, distance, db_descriptors)
        query_img = cv2.imread(query_path)
        show_results(query_img, results, f"Top 5 - {distance} ({bins} bins, {color_space})")

    # Boutons
    tk.Button(btn_frame, text=" Charger une image", command=load_image, bg="#7ba7e0", font=("Arial", 10), padx=10, pady=5).grid(row=0, column=0, padx=15)
    tk.Button(btn_frame, text=" Rechercher", command=run_search, bg="#3bba3f", font=("Arial", 10), padx=10, pady=5).grid(row=0, column=1, padx=15)

    # --- Statut + Image ---
    label_status = tk.Label(main_frame, text="Aucune image chargée", fg="gray", bg="#d1daea", font=("Arial", 10, "italic"))
    label_status.pack(pady=10)
    label_img = tk.Label(main_frame, bg="#d1daea")
    label_img.pack(pady=20)

    root.mainloop()


# ******************** MAIN *********************************

if __name__ == "__main__":
    resize_images()
    build_descriptors()
    run_gui()
