import streamlit as st
from graficos_mortalidade import infant_mortality_per_city, listar_cidades
from graficos_sus import sus_establishments_per_city

st.title("Indicadores Municipais")

cidades = listar_cidades()
cidade_selecionada = st.selectbox("Selecione a cidade:", cidades)

col1, col2 = st.columns(2)

with col1:
    fig_mortalidade = infant_mortality_per_city(cidade_selecionada)
    st.pyplot(fig_mortalidade, use_container_width=True)

with col2:
    fig_sus = sus_establishments_per_city(cidade_selecionada)
    st.pyplot(fig_sus, use_container_width=True)

