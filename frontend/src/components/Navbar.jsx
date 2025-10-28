import { Link } from "react-router-dom";

export default function Navbar() {
  return (
    <nav style={navStyle}>
      <div style={{ fontWeight: "bold", fontSize: "18px" }}>PillingLab</div>
      <div style={menuStyle}>
        <Link to="/" style={linkStyle}>Anasayfa</Link>
        <Link to="/test" style={linkStyle}>Test</Link>
        <Link to="/about" style={linkStyle}>Hakkında</Link>
      </div>
    </nav>
  );
}

const navStyle = {
  display: "flex",
  justifyContent: "space-between",
  alignItems: "center",
  padding: "12px 24px",
  background: "#111",
  color: "#fff",
};

const menuStyle = {
  display: "flex",
  gap: "20px",
};

const linkStyle = {
  color: "#fff",
  textDecoration: "none",
  fontWeight: 500,
};
