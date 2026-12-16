import { bridge, openExternal } from "../api";
import { useStore } from "../store";

export const SIGNATURE = "Tesseract Studio / Emerson de Souza Gonçalves";
export const SIGNATURE_URL = "https://portifolio-henna-omega.vercel.app/";

export function SignatureLink() {
  return (
    <a
      href={SIGNATURE_URL}
      target="_blank"
      rel="noopener noreferrer"
      onClick={(e) => {
        e.preventDefault();
        openExternal(SIGNATURE_URL);
      }}
    >
      {SIGNATURE}
    </a>
  );
}

const LIBRARIES = [
  ["PyTorch", "BSD"],
  ["Hugging Face Transformers e Diffusers", "Apache 2.0"],
  ["trimesh", "MIT"],
  ["rembg", "MIT"],
  ["Instant Meshes (pynanoinstantmeshes)", "BSD"],
  ["three.js e React Three Fiber", "MIT"],
  ["FastAPI", "MIT"],
  ["Model Context Protocol SDK", "MIT"],
  ["Fonte Archivo", "SIL Open Font License"],
];

export function About() {
  const system = useStore((s) => s.system);
  const engines = useStore((s) => s.engines);
  const b = bridge();

  return (
    <div className="page" style={{ maxWidth: 860 }}>
      <div className="about-hero">
        <h1>Tesseract 3D Studio</h1>
        <p className="muted" style={{ margin: 0, fontSize: 16 }}>
          {`Versão ${system?.app.version ?? ""}. Modelos 3D a partir de imagens, para impressão e jogos, rodando no seu computador.`}
        </p>
        <p style={{ margin: "8px 0 0", fontSize: 15 }}>
          Desenvolvido por <SignatureLink />
        </p>
      </div>

      <div className="stack" style={{ gap: 16 }}>
        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Motores de IA</h2>
          <table className="table">
            <tbody>
              {engines.map((e) => (
                <tr key={e.id}>
                  <td style={{ fontWeight: 600 }}>{e.name}</td>
                  <td>
                    <a
                      href={e.license_url}
                      onClick={(ev) => {
                        ev.preventDefault();
                        openExternal(e.license_url);
                      }}
                    >
                      {e.license_name}
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted" style={{ margin: 0 }}>
            Os modelos não vêm com o programa: cada um é baixado por você, que aceita a licença dele. Confira os termos antes de uso comercial.
          </p>
        </section>

        <section className="card card-pad stack">
          <h2 style={{ fontSize: 17 }}>Bibliotecas</h2>
          <table className="table">
            <tbody>
              {LIBRARIES.map(([name, license]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td className="muted">{license}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        {system && (
          <section className="card card-pad stack">
            <h2 style={{ fontSize: 17 }}>Seus dados</h2>
            <p className="muted" style={{ margin: 0 }}>
              Imagens, modelos gerados, histórico e configurações ficam nesta pasta. Nada é enviado para a internet, a não ser que você use o assistente com o Claude.
            </p>
            <code className="code">{system.data_dir}</code>
            {b && (
              <div>
                <button type="button" className="btn btn-ghost" onClick={() => b.show_in_folder(system.data_dir)}>
                  Abrir pasta
                </button>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
