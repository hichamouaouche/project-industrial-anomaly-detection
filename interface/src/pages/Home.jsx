import { CLASS_STYLE, EXAMPLES } from "../constants.js";

// Écran 1 : Accueil
export default function Home({ onStart }) {
  return (
    <div className="page">
      <section className="hero">
        <p className="eyebrow">Contrôle qualité industriel</p>
        <h1>SurfaceGuard</h1>
        <p className="lead">
          Déposez la photo d'une surface ou d'un équipement : l'application indique s'il est en{" "}
          <strong>état normal</strong>, s'il présente un <strong>défaut superficiel</strong> ou un{" "}
          <strong>défaut critique</strong>, avec le niveau de confiance du modèle.
        </p>
        <button className="btn btn-primary btn-xl" onClick={onStart}>
          Analyser une image →
        </button>
        <ul className="chips" aria-label="Technologies">
          <li>MobileNetV2</li>
          <li>Grad-CAM</li>
          <li>API FastAPI</li>
          <li>React</li>
        </ul>
      </section>

      <section className="grid-2">
        <div className="card">
          <h2>Le problème traité</h2>
          <p>
            L'inspection visuelle des surfaces est lente, répétitive et dépend de l'opérateur. Un
            défaut critique non détecté peut provoquer une panne ou un rebut coûteux.
          </p>
          <p>
            Cette application automatise un premier tri à partir d'une image, grâce à un réseau de
            neurones convolutif entraîné sur des carreaux magnétiques.
          </p>
        </div>
        <div className="card">
          <h2>Comment ça marche</h2>
          <ol className="steps">
            <li>Vous envoyez une image depuis cette interface.</li>
            <li>L'API FastAPI la prétraite et la soumet au modèle de Deep Learning.</li>
            <li>Vous obtenez la classe, la confiance, les probabilités et une carte Grad-CAM.</li>
          </ol>
        </div>
      </section>

      <section>
        <h2>Les trois classes reconnues</h2>
        <div className="examples">
          {EXAMPLES.map((ex) => (
            <figure className="example" key={ex.file}>
              <img src={`/examples/${ex.file}`} alt={`Exemple : ${CLASS_STYLE[ex.cls].label}`} />
              <figcaption style={{ borderColor: CLASS_STYLE[ex.cls].color }}>
                {CLASS_STYLE[ex.cls].label}
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      <p className="note">
        Prototype pédagogique : le résultat est une aide à la décision produite par une intelligence
        artificielle, il ne remplace pas l'avis d'un technicien qualifié.
      </p>
    </div>
  );
}
